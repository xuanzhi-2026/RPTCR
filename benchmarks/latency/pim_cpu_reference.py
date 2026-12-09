"""Produce per-image reference IDs with original EMA restore and sequential TF reads."""

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import csv
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bench_pimnet import load_backend
from measure import sample_images
from rptcr import pimnet, pimnet_graph


def main():
    parser=argparse.ArgumentParser()
    for name in ['pimnet','checkpoint','lmdb','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    tf,_=load_backend(args.pimnet)
    from config import get_args
    from data_provider.data_utils import get_vocabulary
    from model import Model
    cfg=get_args([])
    vocab=get_vocabulary('LOWERCASE')[0]
    def factory(steps):
        return Model(len(vocab),cfg.num_block,cfg.embed_dim,cfg.att_dim,cfg.num_head,
                     cfg.hidden_units,steps,seq_len=cfg.max_len,is_training=False)
    g=pimnet_graph.build_graph(tf,factory)
    rows=sample_images(args.lmdb,512,8376)
    with pimnet_graph.open_session(tf,g,args.checkpoint) as sess, args.output.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['index','native','reference'])
        for i,payload,_ in rows:
            with Image.open(io.BytesIO(payload)) as im:
                rgb=np.asarray(im.convert('RGB'))
            if rgb.shape[0]>4*rgb.shape[1]:
                rgb=np.rot90(rgb)
            pix=cv2.cvtColor(cv2.resize(rgb,(256,64)),cv2.COLOR_RGB2GRAY)[None,:,:,None].astype(np.float32)
            base,feat=sess.run([g['native'],g['features']],{g['images']:pix})
            revised=pimnet.revise(sess,g,base,feat)['output_ids']
            writer.writerow([i,' '.join(map(str,base[0])),' '.join(map(str,revised[0]))])
if __name__=='__main__':
    main()
