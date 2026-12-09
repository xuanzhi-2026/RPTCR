"""Paired batch-one measurements from compressed bytes in RAM to decoded text."""
import csv
import hashlib
import json
import platform
import random
import statistics
import time
import unicodedata
from pathlib import Path

import lmdb
import numpy as np


def sample_images(directory, size, seed):
    env = lmdb.open(str(directory), readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        population = int(txn.get(b'num-samples'))
        indices = random.Random(seed).sample(range(1, population + 1), size)
        rows = []
        for i in indices:
            payload = txn.get(('image-%09d' % i).encode())
            label = txn.get(('label-%09d' % i).encode()).decode()
            rows.append((i, payload, label))
    env.close()
    return rows


def benchmark(arms, rows, decode, output, repeat, device, metadata, warmup=4):
    # Each arm preprocesses the same bytes and returns its full token sequence.
    for _, payload, _ in rows[:warmup]:
        for run in arms.values():
            decode(run(payload))
    rng = random.Random(8376)
    fields = ['repeat', 'index', 'arm', 'ms', 'word', 'correct', 'tokens']
    records = []
    edits = 0
    for rep in range(repeat):
        ordered = list(rows)
        rng.shuffle(ordered)
        for index, payload, label in ordered:
            names = list(arms)
            rng.shuffle(names)
            ids = {}
            for name in names:
                start = time.perf_counter()
                ids[name] = arms[name](payload)
                word = decode(ids[name])
                stop = time.perf_counter()
                records.append([rep, index, name, (stop-start)*1000, word,
                                word == normalize(label), ' '.join(map(str, ids[name]))])
            if ids['reference'] != ids['optimized']:
                raise ValueError('Optimized token mismatch at image %s' % index)
            if not rep and ids['reference'] != ids['native']:
                edits += 1
    out = Path(output)
    with out.with_suffix('.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(records)
    summary = dict(metadata, device=device, platform=platform.platform(), n=len(rows), repeat=repeat,
                   warmup_images=min(warmup, len(rows)), reference_revised_images=edits,
                   token_mismatches=0, batch_size=1, seed=8376,
                   input_sha256=hashlib.sha256(b''.join(hashlib.sha256(r[1]).digest() for r in rows)).hexdigest(),
                   timing='RAM encoded image through decoded normalized word; excludes disk I/O; one image per call')
    summary['arms'] = {}
    for name in arms:
        data = [r for r in records if r[2] == name]
        ms = [r[3] for r in data]
        summary['arms'][name] = {'mean_ms': statistics.mean(ms), 'median_ms': statistics.median(ms),
                                 'p95_ms': float(np.percentile(ms, 95)),
                                 'correct_images': sum(r[5] for r in data if r[0]==0)}
    with out.with_suffix('.json').open('x') as fp:
        json.dump(summary, fp, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def normalize(word):
    ascii_word = unicodedata.normalize('NFKD',word).encode('ascii','ignore').decode()
    return ''.join(c for c in ascii_word.lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
