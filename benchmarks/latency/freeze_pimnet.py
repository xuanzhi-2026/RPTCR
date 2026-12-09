"""Export only inference operations and the checkpoint EMA values."""

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import hashlib
import json
from pathlib import Path
from bench_pimnet import load_backend, add_batched_graph
from rptcr import pimnet_graph


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    tf,version=load_backend(a.source)
    from config import get_args
    from model import Model
    from data_provider.data_utils import get_vocabulary
    cfg=get_args([])
    vocab,_,_=get_vocabulary('LOWERCASE')
    models=[]
    def create(steps):
        model=Model(len(vocab),cfg.num_block,cfg.embed_dim,cfg.att_dim,cfg.num_head,
                    cfg.hidden_units,steps,seq_len=cfg.max_len,is_training=False)
        models.append(model)
        return model
    g=pimnet_graph.build_graph(tf,create)
    scores=add_batched_graph(tf,g,models[0])
    with g['graph'].as_default(), tf.variable_scope('model',reuse=True):
        positions=models[0].position_embedding(resue=True)
        extended=create(10)
        native10=extended.iterative_decoder(g['features'],input_labels=g['labels'],pos_embedding=positions)[1]
    handles={k:g[k].name for k in ['images','native','features','supplied','tokens','read_logits']}
    handles.update(selected=scores.name,native_T10=native10.name)
    with pimnet_graph.open_session(tf,g,a.checkpoint) as sess:
        frozen=tf.graph_util.convert_variables_to_constants(
            sess,g['graph'].as_graph_def(),[v.split(':')[0] for v in handles.values()])
    for node in frozen.node:
        node.device=''
    content=frozen.SerializeToString()
    a.output.write_bytes(content)
    facts=dict(tensors=handles,vocab=vocab,tensorflow_export=version,
               file_sha256=hashlib.sha256(content).hexdigest(),
               source_checkpoint=a.checkpoint.name,checkpoint_data_sha256=hashlib.sha256(
                   Path(str(a.checkpoint)+'.data-00000-of-00001').read_bytes()).hexdigest())
    a.output.with_suffix('.json').write_text(json.dumps(facts,indent=2))
if __name__=='__main__':
    main()
