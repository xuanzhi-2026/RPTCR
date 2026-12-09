# Packaging validation

[Back to README](../README.md)

Validation covers source extraction, synthetic unit behavior, RTX 5090 end-to-end latency and cross-backend parity checks, and full 14-benchmark (`419,314`-image) fixed-candidate acceptance verification.

## Original checks: 2026-09-07

| Check | Outcome |
| --- | --- |
| MDiff readout source lock | `rptcr/mdiff.py` matched the complete frozen source byte for byte; SHA-256 `0d6ebe9c74cf64559a172c0e4b2ef87cd8542e2d2af6614c075122ca8b3604b4` |
| Complete synthetic unit suite | 14 tests passed, no skips, using Python 3.9.6, NumPy 1.26.4 and PyTorch 2.2.0 on macOS ARM CPU |
| PIMNet source arithmetic equivalence | 256 synthetic terminal states, 1,024 threshold comparisons: preparation, active region, all view inputs, assigned logits, float32 log-probabilities, revised IDs and edit counts were bit-exact to extracted original functions; zero mismatches |
| Independent PIMNet review | An independent review checked 100 preparation cases, 100 view/readout cases and 400 threshold cases against the frozen source; zero mismatches |
| Import behavior | Importing the package and PIM modules did not load model backends, modify the environment or create files in the working directory |
| Language syntax | PIM package and helper code parsed as Python 3.6 syntax; the separate MDiff module parsed as Python 3.8 syntax |
| Illustrative example | Synthetic logits with threshold 2 revised `[[0,0]]` to `[[1,0]]` |

## Local checks: 2026-09-20

| Check | Outcome |
| --- | --- |
| Synthetic unit suite | 11 tests passed; 3 PyTorch-dependent tests were skipped because PyTorch was not installed |
| Illustrative example | Passed using synthetic logits |
| Documentation reorganization | All 44 relative links resolve; the three Python API snippets parse successfully |
| Source preservation after reorganization | Code, configurations, examples, and tests are byte-identical to the preceding revision |

The three skipped tests were included in the complete 2026-09-07 run above.

## Real-model latency, parity, and full-benchmark checks: 2026-12

| Check | Outcome |
| --- | --- |
| MDiff4STR RTX 5090 single-image latency | 512 WordArt images (`BS=1, FP32`, 3 repeats/image): native `T=5` `7.79 / 11.52 ms` (mean / P95), 4-view batched RPTCR `9.76 / 13.48 ms` (`+25.2%`), shared-KV + CUDA Graph `8.67 / 12.39 ms` (`+11.3%`, `0` token mismatches), native `T+K=9` `10.50 / 16.43 ms`; see [mdiff_5090_capture.json](../benchmarks/results/mdiff_5090_capture.json) |
| PIMNet TF-CPU vs. ONNX-CUDA parity & latency | Exported from official EMA checkpoint (`53beaa92...`); `512/512` final decoded words match TensorFlow-CPU (`0` token diffs through first `EOS`); RTX 5090 `BS=1, FP32`: native `T=5` `9.23 / 11.83 ms`, batched 5-view RPTCR `10.47 / 13.08 ms` (`+13.4%`), sequential 5-view loop `13.48 / 16.09 ms` (`+46.0%`, `0` token mismatches vs. batched); see [pimnet_5090_ort.json](../benchmarks/results/pimnet_5090_ort.json) and [pimnet_backend_parity.json](../benchmarks/results/pimnet_backend_parity.json) |
| MDiff4STR Table 3 & full Table 2 parity | `0` per-image differences against Table 3 (`17,702` images) and Table 2 (`419,314` images); across all `419,314` images with fixed candidates, `Relative` cuts harmful word edits from `490` (`Accept-all`) to `74` (`-84.9%`, net rescues `+246` vs. `+201`); see [mdiff_official14_acceptance.json](../benchmarks/results/mdiff_official14_acceptance.json) |
| PIMNet ONNX full 14-benchmark acceptance | `99.59%` per-image agreement on Table 3 (`17,702` images) and `99.01%` across all `419,314` Table 2 images; with fixed candidates on all `419,314` images, `Relative` cuts harmful word edits from `2,425` (`Accept-all`) to `546` (`-77.5%`, net rescues `+1,977` vs. `+1,439`); see [pimnet_official14_acceptance.json](../benchmarks/results/pimnet_official14_acceptance.json) |

## Coverage and limits

The suite covers first EOS, repeated EOS, EOS at the last slot, no EOS, strict threshold equality, equal-score candidates, inactive-slot retention, independent residue masking, assigned readout, one simultaneous update, input immutability, common logit-shift invariance, non-finite rejection and the frozen defaults. MDiff tests use PyTorch tensors and a small fake decoder, without loading OpenOCR or a checkpoint.

The arithmetic comparison ran original PIM function definitions extracted through Python AST, bypassing the experiment modules' import-time environment changes and file handling. It checked extraction consistency on synthetic inputs in one NumPy runtime. Numerical equality across NumPy or TensorFlow versions was not tested.

The TensorFlow/PIMNet graph factory in `rptcr/pimnet_graph.py` was checked statically during initial packaging, and end-to-end checkpoint timing, TensorFlow-to-ONNX parity, and full 14-benchmark evaluation harnesses were subsequently added under [benchmarks](../benchmarks/README.md). Integration requires the external model and input interfaces documented in the [MDiff4STR guide](mdiff4str.md) and [PIMNet guide](pimnet.md).
