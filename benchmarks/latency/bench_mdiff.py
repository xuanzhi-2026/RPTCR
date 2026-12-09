import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from measure import benchmark, normalize, sample_images
from reference_trajectory import native_blc_k5_dual_readout
from rptcr.mdiff import RPTCR_TAU, SLOTS, readout


def native_last(decoder, memory, steps):
    # The paper takes the full final-round posterior. Preserve the upstream
    # block schedule and its one-round delayed, batch-dependent early stop.
    tokens = torch.full((1, SLOTS), decoder.mask_token_id, device=memory.device, dtype=torch.long)
    masked = torch.ones_like(tokens, dtype=torch.bool)
    block = SLOTS // steps
    exiting = False
    for i in range(steps):
        hidden = decoder.forward_decoding(memory, tokens, step_i=i)
        probs = (decoder.tgt_word_prj(hidden) / decoder.temperature).softmax(-1)
        if exiting or i == steps - 1:
            return probs
        confidence, proposed = probs.max(-1)
        after = decoder.get_masked_indice_after_eos(proposed)
        block_valid = torch.zeros_like(masked)
        if i <= 2:
            block_valid[:, :block * (i+1)] = True
        elif i >= steps-2:
            block_valid[:, block * (i-1):] = True
        else:
            block_valid[:, block * (i-1):block * (i+1)] = True
        valid = masked & ~after & block_valid
        weighted = confidence * valid.to(confidence.dtype)
        average = weighted.sum(1, keepdim=True) / valid.sum(1, keepdim=True)
        tokens = torch.where(valid & (weighted > average), proposed, tokens)
        masked = tokens.eq(decoder.mask_token_id)
        exiting = bool(((masked & ~after).sum(-1) <= 1).all())


def fast_k4(decoder, memory, factual):
    base = factual.argmax(-1)
    length = base.shape[1]
    positions = torch.arange(length, device=base.device)
    first = torch.where(base.eq(decoder.eos), positions, length).amin(1, keepdim=True)
    active = positions <= first + 1
    # Upstream MDiff masks every feedback slot when EOS is absent.
    prepared = base.masked_fill((positions > first) | first.eq(length), decoder.mask_token_id)
    group = positions.remainder(4)
    target = group.unsqueeze(0).eq(torch.arange(4, device=base.device).unsqueeze(1))
    inputs = torch.where(target[None] & active[:, None], decoder.mask_token_id, prepared[:, None])
    x = decoder.embedding(inputs.flatten(0, 1))
    x = (decoder.positional_encoding(x) + decoder.pos_embed).reshape(base.shape[0], 4, length, -1)
    # The recognizer's multi-view layer keeps self attention within each
    # view, but projects image keys/values once per layer for all four views.
    for layer in decoder.decoder:
        x = layer(x, memory, sample_k=4)
    assigned = x[:, group, positions, :]
    probs = (decoder.tgt_word_prj(assigned) / decoder.temperature).softmax(-1)
    best, candidate = probs.max(-1)
    original = probs.gather(-1, base[..., None]).squeeze(-1)
    gain = best.clamp_min(1e-12).log() - original.clamp_min(1e-12).log()
    return torch.where(active & (gain > RPTCR_TAU), candidate, base)


class CapturedK4:
    def __init__(self, decoder):
        self.decoder = decoder
        self.entries = {}
        self.setup_ms = {}

    def prepare(self, memory, factual):
        shape = tuple(memory.shape)
        if shape in self.entries:
            return
        torch.cuda.synchronize()
        start = time.perf_counter()
        mem, prob = memory.clone(), factual.clone()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                fast_k4(self.decoder, mem, prob)
        torch.cuda.current_stream().wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fast_k4(self.decoder, mem, prob)
        torch.cuda.synchronize()
        self.entries[shape] = (graph, mem, prob, output)
        self.setup_ms[str(shape)] = 1000 * (time.perf_counter()-start)

    def __call__(self, memory, factual):
        graph, mem, prob, output = self.entries[tuple(memory.shape)]
        mem.copy_(memory)
        prob.copy_(factual)
        graph.replay()
        return output


def load_image(payload, device):
    with Image.open(io.BytesIO(payload)) as decoded:
        image = decoded.convert('RGB')
    w, h = image.size
    bucket = max(1, min(4, round(w/h)))
    dims = [(64,64), (96,48), (112,40), (128,32)][bucket-1]
    pixels = np.asarray(image.resize(dims, Image.Resampling.BICUBIC), dtype=np.float32) / 255.
    t = torch.from_numpy(pixels.transpose(2,0,1).copy())
    return ((t - 0.5)/0.5).unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser()
    for key in ['openocr', 'config', 'checkpoint', 'lmdb', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--images', type=int, default=128)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.capture and args.device != 'cuda':
        parser.error('CUDA Graph requires CUDA')
    sys.path.insert(0,str(args.openocr.resolve()))
    from openrec.modeling import BaseRecognizer
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    assert state_hash == '3b23ecc56cf750a7661697e3d36c826ae35f25eb3457b43ff7880058b60b83cb'
    a = yaml.safe_load(args.config.read_text())['Architecture']
    a['Decoder']['out_channels'] = 97
    model = BaseRecognizer(a).eval().to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu')['state_dict'], strict=True)
    d = model.decoder
    d.sample_k = 0
    d.sampler_step = 5
    vocab = ['[EOS]'] + (args.openocr/'tools/utils/EN_symbol_dict.txt').read_text().splitlines()
    def decode(ids):
        end = ids.index(0) if 0 in ids else len(ids)
        return normalize(''.join(vocab[i] for i in ids[:end]))
    rows = sample_images(args.lmdb, args.images, 8376)
    capture = CapturedK4(d) if args.capture else None
    with torch.inference_mode():
        for _, payload, _ in rows:
            memory = model.encoder(load_image(payload,args.device)).contiguous()
            paper = native_blc_k5_dual_readout(d, memory).terminal_probabilities
            factual = native_last(d, memory, 5)
            if not torch.equal(paper, factual):
                raise ValueError('Native T5 trajectory mismatch')
            if capture is not None:
                capture.prepare(memory, factual)
        def infer(payload, arm):
            memory = model.encoder(load_image(payload,args.device)).contiguous()
            factual = native_last(d, memory, 9 if arm == 'native_T9' else 5)
            if arm == 'reference':
                ids = readout(d, memory, factual, 'K4').output_ids
            elif arm == 'optimized':
                ids = capture(memory, factual) if capture is not None else fast_k4(d, memory, factual)
            elif arm == 'eager_k4':
                ids = fast_k4(d, memory, factual)
            else:
                ids = factual.argmax(-1)
            return ids[0].cpu().tolist()
        arms = {arm: (lambda p, a=arm: infer(p,a)) for arm in ('native','reference','optimized','native_T9')}
        if capture is not None:
            arms['eager_k4'] = lambda p: infer(p,'eager_k4')
        device = torch.cuda.get_device_name() if args.device=='cuda' else 'CPU'
        benchmark(arms, rows, decode, args.output, args.repeat, device,
                  dict(model='MDiff4STR-B', torch=torch.__version__, cuda=torch.version.cuda,
                       tf32=False, checkpoint_sha256=state_hash, capture_setup_ms=capture.setup_ms if capture else {}))
if __name__ == '__main__':
    main()
