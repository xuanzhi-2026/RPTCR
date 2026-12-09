"""Verify every PIMNet native and revised token sequence against TF CPU."""
import argparse
import csv
import json
from pathlib import Path

EOS_TOKEN = '37'


def through_first_eos(token_str):
    tokens = token_str.split()
    return tokens[:tokens.index(EOS_TOKEN) + 1] if EOS_TOKEN in tokens else tokens


p = argparse.ArgumentParser()
p.add_argument('reference', type=Path)
p.add_argument('gpu', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
with a.reference.open() as f:
    cpu = {int(r['index']): r for r in csv.DictReader(f)}
with a.gpu.open() as f:
    gpu = [r for r in csv.DictReader(f) if r['repeat'] == '0']
diff = {}
eos_diff = {}
for arm in ['native', 'reference', 'optimized']:
    selected = [r for r in gpu if r['arm'] == arm]
    assert len(selected) == len(cpu) and {int(r['index']) for r in selected} == set(cpu)
    cpu_arm = arm if arm == 'native' else 'reference'
    diff[arm] = [int(r['index']) for r in selected if r['tokens'] != cpu[int(r['index'])][cpu_arm]]
    eos_diff[arm] = sum(
        through_first_eos(r['tokens']) != through_first_eos(cpu[int(r['index'])][cpu_arm])
        for r in selected
    )
out = {
    'n': len(cpu),
    'compared_full_token_ids': True,
    'TF_CPU_vs_ORT_CUDA_mismatch_indices': diff,
    'through_first_EOS_mismatch_counts': eos_diff,
}
a.output.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
