#!/usr/bin/env python3
"""Export a batch-64 FP32 ONNX graph for PIMNet (shared EMA backbone) used by
eval_pimnet_official14_acceptance.py (native_T5 and K=5 residue verification logits sel_T5).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LAT = Path(__file__).resolve().parents[1] / "latency"
for _p in (_ROOT, _LAT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_pimnet import load_backend
from rptcr import pimnet

BATCH = 64
K = pimnet.K
SLOTS = pimnet.SLOTS


def batched_select(tf, model, base, features, pos_embed):
    """Return selected verification logits [B, 25, V] where position p is read from view (p mod K)."""
    b_sz = base.shape.as_list()[0]
    positions = tf.range(SLOTS)
    eos = tf.equal(base, pimnet.EOS_ID)
    first = tf.where(
        tf.reduce_any(eos, axis=1),
        tf.argmax(tf.cast(eos, tf.int32), 1, output_type=tf.int32),
        tf.fill([b_sz], SLOTS - 1),
    )
    active = positions[None, :] <= first[:, None] + 1
    prepared = tf.where(positions[None, :] > first[:, None], tf.fill([b_sz, SLOTS], pimnet.MASK_ID), base)
    group_ids = tf.math.mod(positions, K)
    group_masks = tf.equal(tf.range(K)[:, None], group_ids[None, :])
    mask_kb = tf.logical_and(active[None, :, :], group_masks[:, None, :])
    views = tf.where(mask_kb, tf.fill([K, b_sz, SLOTS], pimnet.MASK_ID), tf.tile(prepared[None], [K, 1, 1]))
    views = tf.reshape(views, [K * b_sz, SLOTS])
    feat_rank = len(features.shape.as_list())
    feats = tf.tile(features, [K] + [1] * (feat_rank - 1))
    with tf.variable_scope("iterative_decoder", reuse=True):
        logits = model.iterative_decoder.decoder(views, feats, pos_embedding=pos_embed, reuse=True)[0]
    vocab_sz = logits.shape.as_list()[-1]
    logits = tf.transpose(tf.reshape(logits, [K, b_sz, SLOTS, vocab_sz]), [1, 2, 0, 3])
    onehot = tf.one_hot(group_ids, K, dtype=logits.dtype)
    return tf.reduce_sum(logits * onehot[None, :, :, None], axis=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pimnet", type=Path, required=True, help="Path to upstream PIMNet source tree")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to official PIMNet checkpoint prefix")
    ap.add_argument("--output", type=Path, required=True, help="Output directory for ONNX model and meta.json")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    tf, version = load_backend(args.pimnet)
    import tf2onnx
    from config import get_args
    from data_provider.data_utils import get_vocabulary
    from model import Model

    cfg = get_args([])
    vocab, to_id, _ = get_vocabulary("LOWERCASE")
    if to_id["EOS"] != pimnet.EOS_ID or to_id["MASK"] != pimnet.MASK_ID:
        raise RuntimeError("Vocabulary special-token ID drift")

    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(20260905)
        images = tf.placeholder(tf.float32, [BATCH, 64, 256, 1], name="input_images")
        labels = tf.placeholder(tf.int32, [BATCH, 25], name="input_labels")
        m5 = Model(
            len(vocab), cfg.num_block, cfg.embed_dim, cfg.att_dim,
            cfg.num_head, cfg.hidden_units, 5, seq_len=cfg.max_len, is_training=False,
        )
        orig_bb = m5.backbone
        captured = {}

        def capture_bb(imgs):
            out = orig_bb(imgs)
            captured["tu"] = out[1]
            return out

        m5.backbone = capture_bb
        _, _, native_t5, _, _, _, _, _ = m5(images, labels, reuse=False)
        before = [(v.name, v.shape.as_list()) for v in tf.trainable_variables()]
        with tf.variable_scope("model", reuse=True):
            pos_embed = m5.position_embedding(resue=True)
            m10 = Model(
                len(vocab), cfg.num_block, cfg.embed_dim, cfg.att_dim,
                cfg.num_head, cfg.hidden_units, 10, seq_len=cfg.max_len, is_training=False,
            )
            native_t10 = m10.iterative_decoder(captured["tu"], input_labels=labels, pos_embedding=pos_embed)[1]
            base5 = tf.cast(native_t5, tf.int32)
            base10 = tf.cast(native_t10, tf.int32)
            sel5 = tf.identity(batched_select(tf, m5, base5, captured["tu"], pos_embed), name="sel_T5")
            sel10 = tf.identity(batched_select(tf, m5, base10, captured["tu"], pos_embed), name="sel_T10")
        after = [(v.name, v.shape.as_list()) for v in tf.trainable_variables()]
        if before != after:
            raise RuntimeError("Trainable variable drift during verification graph construction")
        step = tf.get_variable("global_step", [], initializer=tf.constant_initializer(0), trainable=False, dtype=tf.int32)
        ema = tf.train.ExponentialMovingAverage(0.997, step)
        saver = tf.train.Saver(ema.variables_to_restore())

    config = tf.ConfigProto(
        allow_soft_placement=False, device_count={"GPU": 0},
        intra_op_parallelism_threads=2, inter_op_parallelism_threads=1,
    )
    outputs = [native_t5.name, native_t10.name, sel5.name, sel10.name]
    with tf.Session(graph=graph, config=config) as sess:
        saver.restore(sess, str(args.checkpoint))
        frozen = tf.graph_util.convert_variables_to_constants(
            sess, graph.as_graph_def(), [v.split(":")[0] for v in outputs]
        )
    for node in frozen.node:
        node.device = ""
    sub = tf.graph_util.extract_sub_graph(frozen, [v.split(":")[0] for v in outputs])
    onnx_path = args.output / "pimnet_t5_t10_rptcr_b64.onnx"
    tf2onnx.convert.from_graph_def(
        sub, input_names=[images.name], output_names=outputs,
        opset=17, output_path=str(onnx_path),
    )
    ckpt_sha = hashlib.sha256(Path(str(args.checkpoint) + ".data-00000-of-00001").read_bytes()).hexdigest()
    if ckpt_sha != "53beaa92eeb4ad3cd8376aa59fb04de64667c524e963658a12a4c4be41aed35e":
        raise RuntimeError(f"Unexpected checkpoint SHA-256: {ckpt_sha}")
    meta = {
        "batch_size": BATCH,
        "K": K,
        "tau": pimnet.TAU,
        "mask_id": pimnet.MASK_ID,
        "eos_id": pimnet.EOS_ID,
        "slots": SLOTS,
        "inputs": {"images": images.name},
        "outputs": {
            "native_T5": native_t5.name,
            "native_T10": native_t10.name,
            "sel_T5": sel5.name,
            "sel_T10": sel10.name,
        },
        "vocab": vocab,
        "tensorflow_export": version,
        "checkpoint_data_sha256": ckpt_sha,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("EXPORT_OK", json.dumps({k: v for k, v in meta.items() if k != "vocab"}, indent=2))


if __name__ == "__main__":
    main()
