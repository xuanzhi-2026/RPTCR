"""Export each inference fetch from the frozen EMA graph with identical FP32 weights."""
import argparse
import json
from pathlib import Path
import tensorflow.compat.v1 as tf
import tf2onnx


def main():
    p=argparse.ArgumentParser()
    p.add_argument('graph',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    meta=json.loads(a.graph.with_suffix('.json').read_text())
    handles=meta['tensors']
    a.dest.mkdir(exist_ok=True)
    for name, inputs, outputs in [
        ('native', ['images'], ['native','features']),
        ('read', ['tokens','supplied'], ['read_logits']),
        ('optimized', ['images'], ['native','selected']),
        ('native_T10', ['images'], ['native_T10'])
    ]:
        print(name, flush=True)
        g=tf.GraphDef()
        g.ParseFromString(a.graph.read_bytes())
        names=[handles[v] for v in outputs]
        g=tf.graph_util.extract_sub_graph(g,[v.split(':')[0] for v in names])
        tf2onnx.convert.from_graph_def(g,input_names=[handles[v] for v in inputs],output_names=names,
                                      opset=17,output_path=str(a.dest/(name+'.onnx')))
    (a.dest/'model.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    main()
