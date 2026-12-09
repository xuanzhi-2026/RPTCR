"""PIMNet: compare five host-driven reads and one graph-resident batch of five."""

import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import argparse
import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from measure import benchmark, normalize, sample_images
from rptcr import pimnet, pimnet_graph


def load_backend(source):
    import tensorflow as framework
    if framework.__version__.startswith('1.'):
        sys.path.insert(0, str(source.resolve()))
        return framework, framework.__version__
    # Isolated copy. The published model imports the TF1 namespaces directly.
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    from tf_keras.src import legacy_tf_layers
    sys.modules.setdefault("tf_keras.legacy_tf_layers", legacy_tf_layers)
    mapped = Path(tempfile.mkdtemp(prefix='pimnet_tf1_api_'))
    for path in source.rglob('*.py'):
        dest = mapped / path.relative_to(source)
        dest.parent.mkdir(exist_ok=True, parents=True)
        code = path.read_text()
        code = code.replace('import tensorflow as tf','import tensorflow.compat.v1 as tf')
        code = code.replace('from tensorflow.contrib import slim', 'import tf_slim as slim')
        code = code.replace('tf.contrib.layers.xavier_initializer()', 'tf.glorot_uniform_initializer()')
        dest.write_text(code)
    sys.path.insert(0, str(mapped))
    return tf, framework.__version__


def add_batched_graph(tf, graph, model):
    with graph['graph'].as_default():
        before = [v.name for v in tf.trainable_variables()]
        base = tf.cast(graph['native'], tf.int32)
        positions = tf.range(pimnet.SLOTS)
        eos = tf.equal(base, pimnet.EOS_ID)
        eos_pos = tf.where(tf.reduce_any(eos, axis=1),
                           tf.argmax(tf.cast(eos, tf.int32), 1, output_type=tf.int32),
                           tf.constant([pimnet.SLOTS-1]))
        active = positions <= eos_pos + 1
        prepared = tf.where(positions[None, :] > eos_pos, tf.fill([1,pimnet.SLOTS], pimnet.MASK_ID), base)
        group_ids = tf.math.mod(positions, pimnet.K)
        group_masks = tf.equal(tf.range(pimnet.K)[:,None], group_ids[None,:])
        views = tf.where(tf.logical_and(active[None,:], group_masks),
                         tf.fill([pimnet.K,pimnet.SLOTS], pimnet.MASK_ID),
                         tf.tile(prepared,[pimnet.K,1]))
        with tf.variable_scope('model',reuse=True):
            pos_embed = model.position_embedding(resue=True)
            with tf.variable_scope('iterative_decoder',reuse=True):
                logits = model.iterative_decoder.decoder(views, tf.tile(graph['features'],[pimnet.K,1,1,1]),
                                                         pos_embedding=pos_embed,reuse=True)[0]
        selected = tf.gather_nd(logits, tf.stack([group_ids, positions],axis=-1))[None, :, :]
        if before != [v.name for v in tf.trainable_variables()]:
            raise RuntimeError('Batched read introduced new variables')
        return selected


def main():
    parser = argparse.ArgumentParser()
    for key in ['pimnet', 'checkpoint', 'lmdb', 'output']:
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--images', type=int, default=128)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.device=='cpu':
        os.environ['CUDA_VISIBLE_DEVICES']=''
    tf, version = load_backend(args.pimnet)
    from config import get_args
    from model import Model
    from data_provider.data_utils import get_vocabulary
    vocabulary, to_id, to_char = get_vocabulary('LOWERCASE')
    assert to_id['EOS']==pimnet.EOS_ID and to_id['MASK']==pimnet.MASK_ID
    cfg = get_args([])
    models = []
    def create(steps):
        model = Model(len(vocabulary),cfg.num_block,cfg.embed_dim,cfg.att_dim,cfg.num_head,
                      cfg.hidden_units,steps,seq_len=cfg.max_len,is_training=False)
        models.append(model)
        return model
    g = pimnet_graph.build_graph(tf,create)
    selected = add_batched_graph(tf,g,models[0])
    config = tf.ConfigProto(intra_op_parallelism_threads=2, inter_op_parallelism_threads=1)
    config.gpu_options.allow_growth=True
    def decode(ids):
        end = ids.index(pimnet.EOS_ID) if pimnet.EOS_ID in ids else len(ids)
        return normalize(''.join(to_char[i] for i in ids[:end]))
    with tf.Session(graph=g['graph'],config=config) as sess:
        g['saver'].restore(sess,str(args.checkpoint))
        if args.device=='cuda' and not any(d.device_type=='GPU' for d in sess.list_devices()):
            raise RuntimeError('GPU was requested but unavailable')
        def infer(payload, arm, trace=None):
            with Image.open(io.BytesIO(payload)) as decoded:
                image = np.asarray(decoded.convert('RGB'))
            if image.shape[0] > 4*image.shape[1]:
                image = np.rot90(image)
            raw = cv2.resize(image,(256,64))
            pixels = cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)[None,:,:,None].astype(np.float32)
            feed = {g['images']: pixels}
            if arm == 'native':
                ids = sess.run(g['native'],feed)
            elif arm == 'reference':
                base,features = sess.run([g['native'],g['features']],feed)
                ids = pimnet.revise(sess,g,base,features)['output_ids']
            else:
                opts = dict(options=tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE),
                            run_metadata=trace) if trace is not None else {}
                base,scores = sess.run([g['native'],selected],feed,**opts)
                _,active = pimnet.prepare(base)
                ids = pimnet.apply_arm(base,active,scores)['output_ids']
            return ids[0].tolist()
        rows=sample_images(args.lmdb,args.images,8376)
        devices = [getattr(d, 'physical_device_desc', d.name) for d in sess.list_devices() if d.device_type=='GPU']
        if args.device == 'cuda':
            trace = tf.RunMetadata()
            infer(rows[0][1], 'optimized', trace)
            if not any('GPU:' in d.device.upper() and any(('Conv2D' in n.node_name or 'MatMul' in n.node_name)
                       for n in d.node_stats) for d in trace.step_stats.dev_stats):
                raise RuntimeError('Could not confirm GPU execution of compute operations')
        arms = {a:(lambda p,name=a:infer(p,name)) for a in ['native','reference','optimized']}
        digest=hashlib.sha256(Path(str(args.checkpoint)+'.index').read_bytes()).hexdigest()
        benchmark(arms,rows,decode,args.output,args.repeat,devices or 'CPU',
                  dict(model='PIMNet',tensorflow=version,checkpoint_index_sha256=digest))
if __name__ == '__main__':
    main()
