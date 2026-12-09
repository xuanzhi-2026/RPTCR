"""Verify every PIMNet native and revised token sequence against TF CPU."""
import argparse
import csv
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('reference',type=Path)
p.add_argument('gpu',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
with a.reference.open() as f:
    cpu={int(r['index']):r for r in csv.DictReader(f)}
with a.gpu.open() as f:
    gpu=[r for r in csv.DictReader(f) if r['repeat']=='0']
diff={}
for arm in ['native','reference','optimized']:
    selected=[r for r in gpu if r['arm']==arm]
    assert len(selected)==len(cpu) and {int(r['index']) for r in selected}==set(cpu)
    cpu_arm=arm if arm=='native' else 'reference'
    diff[arm]=[int(r['index']) for r in selected if r['tokens']!=cpu[int(r['index'])][cpu_arm]]
out={'n':len(cpu),'compared_full_token_ids':True,'TF_CPU_vs_ORT_CUDA_mismatch_indices':diff}
a.output.write_text(json.dumps(out,indent=2))
print(json.dumps(out))
