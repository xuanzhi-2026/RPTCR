"""Summarize paired per-image timing; resample images, retaining their repeats."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def summarize(path):
    meta = json.loads(path.read_text())
    with path.with_suffix('.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    variants = list(meta['arms'])
    n, repeats = meta['n'], meta['repeat']
    keys = sorted({int(row['index']) for row in rows})
    assert len(keys)==n and len(rows)==n*repeats*len(variants)
    order = {key:i for i,key in enumerate(keys)}
    place = {k:np.full((n,repeats),np.nan) for k in variants}
    ids = {k:{} for k in variants}
    for row in rows:
        arm,idx,rep = row['arm'],int(row['index']),int(row['repeat'])
        place[arm][order[idx],rep]=float(row['ms'])
        if idx in ids[arm] and ids[arm][idx]!=row['tokens']:
            raise ValueError('Repeated inference changed tokens')
        ids[arm][idx] = row['tokens']
    assert all(np.isfinite(v).all() for v in place.values())
    for name in ['optimized','eager_k4']:
        if name in ids:
            assert ids[name]==ids['reference']
    sample=np.random.default_rng(8376).integers(0,n,size=(5000,n))
    def interval(delta):
        draws=delta[sample].mean(axis=1)
        return [float(delta.mean()), *np.percentile(draws,[2.5,97.5]).tolist()]
    means={k:v.mean(axis=1) for k,v in place.items()}
    ref=means['reference']-means['native']
    opt=means['optimized']-means['native']
    return dict(model=meta['model'],n=n,repeats=repeats,baseline_ms=means['native'].mean(),
                original_extra_ms=interval(ref),optimized_extra_ms=interval(opt),saved_ms=interval(ref-opt),
                overhead_reduction_pct=100*(ref-opt).mean()/ref.mean(),
                total_reduction_pct=100*(ref-opt).mean()/means['reference'].mean(),
                optimized_over_native_pct=100*opt.mean()/means['native'].mean(),
                token_mismatches=0)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        print(json.dumps(summarize(Path(arg)),indent=2))
