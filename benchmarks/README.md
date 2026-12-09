# Benchmarks and Verification Logs

[Back to README](../README.md)

This directory contains the end-to-end latency harness, cross-backend parity checks, full 14-benchmark (`419,314`-image) fixed-candidate acceptance evaluation scripts, and raw JSON/CSV measurement logs.

## 1. End-to-end single-image latency (`BS=1, FP32`)

**Protocol:**
- **Hardware & precision:** NVIDIA GeForce RTX 5090, FP32 (`TF32` disabled), batch size `1`.
- **Sample:** `512` deterministic WordArt images sampled with fixed seed `8376` ([latency/wordart512_manifest.json](latency/wordart512_manifest.json), aggregate input SHA-256 `45d9dc9f77655b0142741bac3f38cafa0abc60161db39bd7a1c40cbbe6493799`).
- **Timing scope:** Wall-clock time from compressed image bytes in RAM through image decoding, recognizer preprocessing, visual encoding, native iterative decoding, optional `K`-view verification + selective revision, and CPU word decoding. After 4 warm-up images, all arms are evaluated in randomized order per image across `3` full repeats (`1,536` timed calls per arm).
- **Backends:**
  - **MDiff4STR-B:** PyTorch `2.11.0+cu128` (checkpoint SHA-256 `3b23ecc5...`), preserving native early stopping (`T=5` and `T+K=9` control).
  - **PIMNet:** ONNX Runtime `1.23.2` `CUDAExecutionProvider` exported from the official EMA TensorFlow checkpoint (`53beaa92...`; frozen graph SHA-256 `fd2f11e5...`). Final decoded words match the original TensorFlow-CPU pipeline on `512 / 512` images (`0` token mismatches through first `EOS`; see [results/pimnet_backend_parity.json](results/pimnet_backend_parity.json) and [results/pimnet_tf_reference_ids.csv](results/pimnet_tf_reference_ids.csv)).

| Model & arm | Mean (ms) | Median (ms) | P95 (ms) | Delta vs. Native `T=5` | Correct (`/512`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MDiff4STR Native `T=5` | 7.79 | 6.67 | 11.52 | — | 440 |
| MDiff4STR + RPTCR (`K=4`, batched as in Sec. 3.1) | 9.76 | 8.63 | 13.48 | +1.96 ms (+25.2%) | 442 |
| MDiff4STR + RPTCR (`K=4`, shared KV + CUDA Graph) | 8.67 | 7.55 | 12.39 | +0.88 ms (+11.3%) | 442 |
| MDiff4STR Native `T+K=9` | 10.50 | 8.70 | 16.43 | +2.71 ms (+34.7%) | 438 |
| PIMNet Native `T=5` (ONNX CUDA) | 9.23 | 8.22 | 11.83 | — | 327 |
| PIMNet + RPTCR (`K=5`, batched in one pass) | 10.47 | 9.45 | 13.08 | +1.24 ms (+13.4%) | 330 |
| PIMNet + RPTCR (`K=5`, sequential loop of Sec. 3.1) | 13.48 | 12.46 | 16.09 | +4.25 ms (+46.0%) | 330 |

*(Percentage deltas are computed from unrounded means in the raw JSON summaries.)*

**Raw logs & summaries:**
- MDiff4STR summary and per-image timings: [results/mdiff_5090_capture.json](results/mdiff_5090_capture.json), [results/mdiff_5090_capture.csv](results/mdiff_5090_capture.csv)
- PIMNet summary and per-image timings: [results/pimnet_5090_ort.json](results/pimnet_5090_ort.json), [results/pimnet_5090_ort.csv](results/pimnet_5090_ort.csv)
- PIMNet TF-CPU vs. ONNX-CUDA parity record: [results/pimnet_backend_parity.json](results/pimnet_backend_parity.json), [results/pimnet_tf_reference_ids.csv](results/pimnet_tf_reference_ids.csv)

**Reproduction commands:**

```bash
# MDiff4STR single-image latency (PyTorch CUDA)
python benchmarks/latency/bench_mdiff.py \
  --openocr /path/to/OpenOCR \
  --config /path/to/mdiff4str_base/config.yml \
  --checkpoint /path/to/mdiff4str_base/best.pth \
  --lmdb /path/to/WordArt \
  --images 512 --repeat 3 --capture \
  --output benchmarks/results/mdiff_5090_capture

# PIMNet freeze -> ONNX export -> single-image latency (ONNX Runtime CUDA)
python benchmarks/latency/freeze_pimnet.py \
  --pimnet /path/to/PIMNet \
  --checkpoint /path/to/model.ckpt-1000000 \
  --output /tmp/pimnet_ema.pb
python benchmarks/latency/convert_pim_onnx.py /tmp/pimnet_ema.pb /tmp/pimnet_onnx
python benchmarks/latency/bench_pim_onnx.py \
  --model /tmp/pimnet_onnx \
  --lmdb /path/to/WordArt \
  --images 512 --repeat 3 \
  --output benchmarks/results/pimnet_5090_ort
```

---

## 2. Full 14-benchmark (`419,314`-image) fixed-candidate acceptance evaluation

To evaluate Table 3's fixed-candidate acceptance comparison without the 2,000-image-per-dataset cap (`17,702` images), we ran `Native`, `Accept-all` (`Delta_i > 0`), `Absolute` (`Delta_i > 0` and `q_i(c_i) > eta`), and `Relative` (`Delta_i > tau`) on the exact same grouped verification distributions across all `419,314` images of the 14 Table 2 benchmarks (`6` Common + `7` Union14M + `OST`), keeping all development-calibrated thresholds frozen:

- **MDiff4STR (`T=5, K=4`):** `eta = 0.5290107727050781`, `tau = 0.8817490935325623`. Reproduces Table 3 (`17,702` images) and Table 2 (`419,314` images) with **`0` per-image differences** (`100.0000%` agreement).
- **PIMNet (`T=5, K=5`, ONNX Runtime CUDA port, `B=64`):** `eta = 0.5158744156360626`, `tau = 1.404470682144165` (ONNX SHA-256 `023759e5...`). Agrees with the archived TensorFlow-CPU pipeline on `99.59%` of Table 3's `17,702` images and `99.01%` of all `419,314` Table 2 images.

| Model (`N = 419,314`) | Rule | Pooled Acc. (%) | Correct Words | Rescues vs. Native | Harms vs. Native | Net Rescues | Harm Reduction vs. `Accept-all` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MDiff4STR | Native | 87.0906 | 365,183 | 0 | 0 | 0 | — |
| MDiff4STR | Accept-all | 87.1385 | 365,384 | 691 | 490 | +201 | — |
| MDiff4STR | Absolute | 87.1385 | 365,384 | 429 | 228 | +201 | 53.5% |
| MDiff4STR | Relative (RPTCR) | 87.1492 | 365,429 | 320 | 74 | +246 | **84.9%** |
| PIMNet (ONNX port) | Native | 46.2553 | 193,955 | 0 | 0 | 0 | — |
| PIMNet (ONNX port) | Accept-all | 46.5985 | 195,394 | 3,864 | 2,425 | +1,439 | — |
| PIMNet (ONNX port) | Absolute | 46.7111 | 195,866 | 3,570 | 1,659 | +1,911 | 31.6% |
| PIMNet (ONNX port) | Relative (RPTCR) | 46.7268 | 195,932 | 2,523 | 546 | +1,977 | **77.5%** |

**Scripts & complete per-benchmark JSON reports:**
- Evaluators: [acceptance/eval_mdiff_official14_acceptance.py](acceptance/eval_mdiff_official14_acceptance.py), [acceptance/eval_pimnet_official14_acceptance.py](acceptance/eval_pimnet_official14_acceptance.py), [acceptance/export_pimnet_b64_onnx.py](acceptance/export_pimnet_b64_onnx.py)
- Reports (including Gate-1 `17,702`-image verification, per-dataset `R/H` counts, macro/pooled metrics, paired bootstrap 95% CIs, and Table 3 `T+K=9` word-edit outcomes): [results/mdiff_official14_acceptance.json](results/mdiff_official14_acceptance.json), [results/pimnet_official14_acceptance.json](results/pimnet_official14_acceptance.json), [results/paired_accuracy_table2.json](results/paired_accuracy_table2.json), [results/table3_word_edit_outcomes.csv](results/table3_word_edit_outcomes.csv)

## Directory layout

| Path | Description |
| --- | --- |
| [latency](latency) | Batch-1 end-to-end timing scripts, ONNX exporters, TF-CPU parity checker, and 512-image WordArt manifest |
| [acceptance](acceptance) | Full 14-benchmark (`419,314`-image) fixed-candidate acceptance evaluators and batch-64 ONNX exporter |
| [results](results) | Raw per-image timing CSVs, backend parity records, and full 14-benchmark JSON reports |
