# RPTCR

**Residue-Partitioned Terminal Cloze Revision for scene text recognition.**

RPTCR revises a recognizer's final prediction without additional training. It verifies groups of predicted tokens using cached visual features and the remaining text, then selectively accepts replacements.

This repository contains the revision code used with MDiff4STR and PIMNet, their experiment settings, and unit tests. The code takes a recognizer's terminal state as input; the model, checkpoint, and image-to-text runner are supplied separately.

[MDiff4STR guide](docs/mdiff4str.md) · [PIMNet guide](docs/pimnet.md) · [Evaluation notes](docs/evaluation.md) · [Benchmarks and logs](benchmarks/README.md)

## Method

![RPTCR method overview](assets/method.png)

Figure 2 from the paper: (a) residue-partitioned cloze verification and (b) same-view selective revision. Three groups are shown for illustration; the experiment settings are listed below. [PDF](assets/method.pdf)

1. **Residue-partitioned cloze verification.** Group positions by their index modulo `K`. Mask each group in a separate copy of the final prediction and read its verification distribution using cached visual features and the remaining characters.
2. **Same-view selective revision.** Compare the candidate and original token under that same distribution. Accept a replacement when `log p(candidate) - log p(original) > tau`.

Each position is read from its assigned masked view. All views use the original sequence, and accepted replacements are applied together.

## Run the example

The synthetic example shows how the edit threshold keeps or replaces a token. It uses NumPy and requires no model checkpoint:

```bash
git clone https://github.com/xuanzhi-2026/RPTCR.git
cd RPTCR
python -m pip install numpy
python -m examples.synthetic_gate
```

Expected output:

```text
Constructed input: [[0, 0]]
Revised token IDs: [[1, 0]]
Accepted positions: [[True, False]]
```

The two positions have log-probability advantages of `3.0` and `0.5`. With a threshold of `2.0`, only the first token is replaced. See [examples/synthetic_gate.py](examples/synthetic_gate.py) for the inputs.

## Use with a recognizer

The experiments used separate environments for the two recognizers. The guides explain how to connect each model's terminal state to RPTCR.

| Recognizer | Environment | Guide |
| --- | --- | --- |
| MDiff4STR | Python 3.8.20, PyTorch 2.2.0+cu118, CUDA 11.8 | [MDiff4STR](docs/mdiff4str.md) |
| PIMNet | Python 3.6.13, TensorFlow 1.12.0, NumPy 1.16.6, CPU | [PIMNet](docs/pimnet.md) |

Native decoding is followed by the additional verification views below:

| Recognizer | Native decoding steps | Verification views | Edit threshold |
| --- | --- | --- | --- |
| MDiff4STR-B | Up to 5, preserving early exit | 4 | `0.8817490935325623` |
| PIMNet | 5 | 5 | `1.404470682144165` |

The JSON files in [configs](configs) describe these settings; the Python modules use matching constants rather than loading the files at runtime. Keep the recognizer's weights, preprocessing, vocabulary, and decoding settings fixed when comparing native and revised outputs. See [evaluation notes](docs/evaluation.md) for comparison details and token handling.

## Benchmarks and logs

End-to-end single-image latency (`BS=1, FP32`, 512 WordArt images on an RTX 5090, compressed bytes in RAM to decoded word), TensorFlow-to-ONNX parity records, and full 14-benchmark (`419,314`-image) fixed-candidate acceptance scripts and JSON/CSV logs are in [benchmarks](benchmarks/README.md):

- **MDiff4STR (PyTorch CUDA):** native `T=5` `7.79 / 11.52 ms` (mean / P95); batched 4-view RPTCR `9.76 / 13.48 ms` (`+25.2%`); native `T+K=9` `10.50 / 16.43 ms` (`+34.7%`).
- **PIMNet (ONNX Runtime CUDA port of the TensorFlow pipeline, `512/512` matching decoded words):** native `T=5` `9.23 / 11.83 ms`; batched 5-view RPTCR `10.47 / 13.08 ms` (`+13.4%`), with outputs identical to the sequential 5-view loop (`13.48 / 16.09 ms`, `+46.0%`).
- **Full 14-benchmark (`419,314`-image) fixed-candidate acceptance:** cuts harmful word edits vs. `Accept-all` from `490` to `74` (`-84.9%`) on MDiff4STR (`0` per-image diffs vs. Table 2 and Table 3) and from `2,425` to `546` (`-77.5%`) on the PIMNet ONNX port (`99.0%` per-image agreement with Table 2).

See [benchmarks/README.md](benchmarks/README.md) and [benchmarks/results](benchmarks/results) for reproduction commands and raw per-image logs.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover residue masking, assigned-view readout, simultaneous replacement, threshold ties, EOS handling, and input preservation. Three tensor tests require PyTorch and are skipped when it is absent. See [validation](docs/validation.md) for test results and coverage.

## Repository layout

| Path | Contents |
| --- | --- |
| [rptcr](rptcr) | MDiff4STR readout, PIMNet revision, and TensorFlow graph helper |
| [configs](configs) | Model-specific settings |
| [examples](examples) | Synthetic acceptance example |
| [tests](tests) | Unit tests and source checks |
| [docs](docs) | Backend guides, evaluation, validation, and source provenance |
| [benchmarks](benchmarks) | End-to-end latency harness, full 14-benchmark acceptance evaluators, and measurement logs |
| [assets](assets) | Method figure from the paper |

## Upstream code and license

The recognizer implementations are [OpenOCR / MDiff4STR](https://github.com/Topdu/OpenOCR) and [PIMNet](https://github.com/Pay20Y/PIMNet). Follow their documentation to obtain the model code and checkpoints, and cite the corresponding papers when using those recognizers. [Source provenance](docs/provenance.md) lists the versions used and the origin of the revision code.

A license for this repository has not yet been selected. The external recognizers and their assets remain subject to their respective upstream licenses.
