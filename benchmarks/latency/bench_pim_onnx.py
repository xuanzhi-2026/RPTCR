import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import collections
import hashlib
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from measure import benchmark, normalize, sample_images
from rptcr import pimnet


def pixels(payload):
    with Image.open(io.BytesIO(payload)) as im:
        rgb=np.asarray(im.convert('RGB'))
    if rgb.shape[0]>4*rgb.shape[1]:
        rgb=np.rot90(rgb)
    return cv2.cvtColor(cv2.resize(rgb,(256,64)),cv2.COLOR_RGB2GRAY)[None,:,:,None].astype(np.float32)


def main():
    parser=argparse.ArgumentParser()
    for key in ['model','lmdb','output']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--images',type=int,default=512)
    parser.add_argument('--repeat',type=int,default=3)
    a=parser.parse_args()
    meta=json.loads((a.model/'model.json').read_text())
    h=meta['tensors']
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise ValueError('CUDAExecutionProvider unavailable')
    providers=[('CUDAExecutionProvider', {'use_tf32':'0','cudnn_conv_algo_search':'HEURISTIC'}),'CPUExecutionProvider']
    def session(name,profile=False):
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        options.enable_profiling=profile
        if profile:
            options.profile_file_prefix=str(Path(tempfile.gettempdir())/'rptcr-pimnet')
        sess=ort.InferenceSession(str(a.model/(name+'.onnx')),options,providers=providers)
        if sess.get_providers()[0]!='CUDAExecutionProvider':
            raise RuntimeError('ORT fell back to CPU')
        return sess
    samples=sample_images(a.lmdb,a.images,8376)
    # Confirm the convolutional encoder and the decoder matrix products run on the GPU.
    probe=session('optimized',True)
    probe.run(None,{h['images']:pixels(samples[0][1])})
    events=json.loads(Path(probe.end_profiling()).read_text())
    ops=collections.Counter((e['args'].get('provider',''),e['args'].get('op_name','')) for e in events if e['cat']=='Node')
    gpu_ops={op:n for (provider,op),n in ops.items() if provider=='CUDAExecutionProvider'}
    if not any('Conv' in op for op in gpu_ops) or not any('MatMul' in op or 'Gemm' in op for op in gpu_ops):
        raise RuntimeError('Missing CUDA encoder or decoder operators: '+str(gpu_ops))
    del probe
    sessions={k:session(k) for k in ['native','optimized','native_T10','read']}
    # The reference Python acceptance path remains byte-for-byte identical.
    class SingleView:
        def run(self, fetch, feeds):
            return sessions['read'].run([fetch],feeds)[0]
    adapter=SingleView()
    def infer(payload,arm):
        feed={h['images']:pixels(payload)}
        if arm in ('native','native_T10'):
            return sessions[arm].run([h[arm]],feed)[0][0].tolist()
        if arm=='reference':
            base,feat=sessions['native'].run([h['native'],h['features']],feed)
            result=pimnet.revise(adapter,h,base,feat)
        else:
            base,scores=sessions['optimized'].run([h['native'],h['selected']],feed)
            _,active=pimnet.prepare(base)
            result=pimnet.apply_arm(base,active,scores)
        return result['output_ids'][0].tolist()
    def decode(ids):
        end=ids.index(pimnet.EOS_ID) if pimnet.EOS_ID in ids else len(ids)
        return normalize(''.join(meta['vocab'][i] for i in ids[:end]))
    arms={name:(lambda payload,arm=name:infer(payload,arm)) for name in ['native','reference','optimized','native_T10']}
    benchmark(arms,samples,decode,a.output,a.repeat,'CUDAExecutionProvider',dict(
        model='PIMNet',onnxruntime=ort.__version__,tf32=False,profile_cuda_ops=gpu_ops,
        profile_cpu_ops={op:n for (provider,op),n in ops.items() if provider=='CPUExecutionProvider'},
        graph_sha256=meta['file_sha256'],gpu_options=sessions['optimized'].get_provider_options().get('CUDAExecutionProvider',{})))
if __name__=='__main__':
    main()
