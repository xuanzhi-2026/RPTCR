#!/usr/bin/env python3
"""Experiment B2: Full Official-14 (419,314 images, all 14 Table 2 benchmarks)
fixed-candidate acceptance rule comparison for PIMNet (T=5, K=5):
  Native vs. Accept-all vs. Absolute (eta=0.5158744156360626) vs. Relative (tau=1.404470682144165).

Gate 1 first evaluates the exact 17,702-image Table 3 panel (EVAL14_BALANCED_2000),
verifies 100% image/target SHA256 integrity, and logs ONNX-CUDA vs archived TF-CPU agreement.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import string
import time
import unicodedata
from pathlib import Path

import cv2
import lmdb
import numpy as np
import onnxruntime as ort
from PIL import Image

ASCII_ALNUM = set(string.ascii_letters + string.digits)
COMMON6 = ["IIIT5k", "SVT", "IC13_857", "IC15_1811", "SVTP", "CUTE80"]
U14M7 = ["Curve", "Multi-Oriented", "Artistic", "Contextless", "Salient", "Multi-Words", "General"]
ALL14 = COMMON6 + U14M7 + ["OST"]
ARMS = ["Native", "Accept-all", "Absolute", "Relative"]

FROZEN_ETA = 0.5158744156360626
FROZEN_TAU = 1.404470682144165


def gate(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError("GATE FAILED: " + msg)


def normalize_nfkd(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return "".join(c for c in s if c in ASCII_ALNUM).lower()


def normalize_target(raw: bytes | str) -> str:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    return "".join(c for c in str(raw) if c in ASCII_ALNUM).lower()


def preprocess_one(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as im:
        rgb = np.asarray(im.convert("RGB"))
    if rgb.shape[0] > 4 * rgb.shape[1]:
        rgb = np.rot90(rgb)
    gray = cv2.cvtColor(cv2.resize(rgb, (256, 64)), cv2.COLOR_RGB2GRAY)
    return gray[:, :, None].astype(np.float32)


def exact_mcnemar(rescue: int, harm: int) -> float:
    d = int(rescue) + int(harm)
    if d == 0:
        return 1.0
    k = min(int(rescue), int(harm))
    if 2 * k >= d:
        return 1.0
    lp = math.lgamma(d + 1) - math.lgamma(k + 1) - math.lgamma(d - k + 1) - d * math.log(2.0)
    s = t = 1.0
    for j in range(k, 0, -1):
        t *= j / (d - j + 1)
        s += t
    return min(1.0, 2.0 * math.exp(lp + math.log(s)))


def pair_stats(cand_vec: np.ndarray, base_vec: np.ndarray) -> dict:
    c = np.asarray(cand_vec, dtype=bool)
    b = np.asarray(base_vec, dtype=bool)
    r = int(np.sum(c & ~b))
    h = int(np.sum(~c & b))
    n = int(len(c))
    d = r + h
    delta = (r - h) / n
    se = math.sqrt(max(0.0, (d - n * delta * delta) / max(1, n - 1) / n)) if n > 1 else 0.0
    return {
        "N": n,
        "rescue": r,
        "harm": h,
        "net": r - h,
        "delta_pp": 100.0 * delta,
        "paired_normal_95ci_pp": [100.0 * (delta - 1.96 * se), 100.0 * (delta + 1.96 * se)],
        "mcnemar_exact_two_sided_p": exact_mcnemar(r, h),
    }


def resolve_lmdb(physical: str, u14m_root: Path, extra_root: Path) -> Path:
    if physical in {"artistic", "contextless", "curve", "general", "multi_oriented", "multi_words", "salient"}:
        p = u14m_root / physical
    else:
        p = extra_root / physical
    gate((p / "data.mdb").is_file(), f"Missing LMDB for {physical} at {p}")
    return p


def score_batch(base_ids: np.ndarray, sel_logits: np.ndarray, eos_id: int, slots: int) -> dict[str, np.ndarray]:
    base = np.asarray(base_ids, dtype=np.int64)
    eos = base == eos_id
    first = np.where(eos.any(1), eos.argmax(1), slots - 1)
    pos = np.arange(slots)[None, :]
    active = pos <= np.minimum(first + 1, slots - 1)[:, None]

    x = np.asarray(sel_logits, dtype=np.float32)
    x = x - x.max(-1, keepdims=True)
    logq = x - np.log(np.exp(x).sum(-1, keepdims=True))
    cand = logq.argmax(-1)
    top = logq.max(-1)
    inc = np.take_along_axis(logq, base[..., None], axis=-1)[..., 0]
    gain = top - inc
    qp = np.exp(top)
    gate(bool(np.isfinite(gain[active]).all()), "Non-finite gain in PIMNet verification")
    gate(bool(np.isfinite(qp[active]).all()), "Non-finite q_candidate in PIMNet verification")

    elig = active & (cand != base) & (gain > 0.0)
    m_all = elig & (gain.astype(np.float64) > 0.0)
    m_abs = elig & (qp.astype(np.float64) > FROZEN_ETA)
    m_rel = elig & (gain.astype(np.float64) > FROZEN_TAU)
    return {
        "Native": base,
        "Accept-all": np.where(m_all, cand, base),
        "Absolute": np.where(m_abs, cand, base),
        "Relative": np.where(m_rel, cand, base),
        "edits_Accept-all": m_all.sum(axis=1),
        "edits_Absolute": m_abs.sum(axis=1),
        "edits_Relative": m_rel.sum(axis=1),
    }


def evaluate_population(
    sess: ort.InferenceSession,
    in_name: str,
    out_names: list[str],
    batch_size: int,
    vocab: list[str],
    eos_id: int,
    slots: int,
    uids: np.ndarray,
    logicals: np.ndarray,
    physicals: np.ndarray,
    lmdb_indices: np.ndarray,
    image_sha256s: np.ndarray,
    target_sha256s: np.ndarray | None,
    u14m_root: Path,
    extra_root: Path,
    pool: concurrent.futures.ThreadPoolExecutor,
    label: str,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    n_total = len(uids)
    vecs = {arm: np.zeros(n_total, dtype=bool) for arm in ARMS}
    edit_totals = {"Accept-all": 0, "Absolute": 0, "Relative": 0}

    def decode_ids(row: np.ndarray) -> str:
        chars = []
        for idx in row:
            c = int(idx)
            if c == eos_id:
                break
            if 0 <= c < len(vocab):
                chars.append(vocab[c])
        return normalize_nfkd("".join(chars))

    by_phys: dict[str, list[int]] = {}
    for pos, ph in enumerate(physicals.tolist()):
        by_phys.setdefault(ph, []).append(pos)

    CHUNK = batch_size * 16
    done = 0
    t0 = time.time()
    for ph in sorted(by_phys):
        positions = by_phys[ph]
        lmdb_path = resolve_lmdb(ph, u14m_root, extra_root)
        env = lmdb.open(str(lmdb_path), readonly=True, lock=False, readahead=False, meminit=False)
        try:
            with env.begin(write=False) as txn:
                for c_start in range(0, len(positions), CHUNK):
                    sub_pos = positions[c_start : c_start + CHUNK]
                    payloads = []
                    targets = []
                    for g_pos in sub_pos:
                        idx = int(lmdb_indices[g_pos])
                        pay = txn.get(("image-%09d" % idx).encode("ascii"))
                        gate(pay is not None, f"Missing image at {uids[g_pos]}")
                        gate(hashlib.sha256(pay).hexdigest() == image_sha256s[g_pos], f"Image SHA256 drift at {uids[g_pos]}")
                        raw_lbl = txn.get(("label-%09d" % idx).encode("ascii"))
                        gate(raw_lbl is not None, f"Missing label at {uids[g_pos]}")
                        tgt = normalize_target(raw_lbl)
                        if target_sha256s is not None:
                            gate(hashlib.sha256(tgt.encode("utf-8")).hexdigest() == target_sha256s[g_pos],
                                 f"Target SHA256 drift at {uids[g_pos]}")
                        payloads.append(pay)
                        targets.append(tgt)

                    imgs = list(pool.map(preprocess_one, payloads))
                    for b_start in range(0, len(imgs), batch_size):
                        sl = imgs[b_start : b_start + batch_size]
                        actual = len(sl)
                        if actual < batch_size:
                            arr = np.stack(sl + [sl[-1]] * (batch_size - actual), axis=0)
                        else:
                            arr = np.stack(sl, axis=0)
                        base_out, sel_out = sess.run(out_names, {in_name: arr})
                        scored = score_batch(base_out[:actual], sel_out[:actual], eos_id, slots)
                        for arm in ("Accept-all", "Absolute", "Relative"):
                            edit_totals[arm] += int(scored["edits_" + arm].sum())
                        for k in range(actual):
                            g_pos = sub_pos[b_start + k]
                            tgt = targets[b_start + k]
                            for arm in ARMS:
                                vecs[arm][g_pos] = (decode_ids(scored[arm][k]) == tgt)
                    done += len(sub_pos)
                    if done % (CHUNK * 20) < len(sub_pos) or done == n_total:
                        el = time.time() - t0
                        print(f"[{label}] {done}/{n_total} ({100*done/n_total:.1f}%) in {el:.1f}s ({done/max(el,1e-3):.0f} img/s)", flush=True)
        finally:
            env.close()
    gate(done == n_total, f"Coverage mismatch in {label}: {done} != {n_total}")
    return vecs, edit_totals


def summarize_results(logicals: np.ndarray, vecs: dict[str, np.ndarray], edit_totals: dict[str, int], draws: int = 10000) -> dict:
    domains_present = sorted(set(logicals.tolist()))
    by_domain = {}
    rng = np.random.default_rng(20260916)

    pairs_to_boot = [
        ("Relative_vs_Accept-all", "Relative", "Accept-all"),
        ("Relative_vs_Absolute", "Relative", "Absolute"),
        ("Relative_vs_Native", "Relative", "Native"),
        ("Accept-all_vs_Native", "Accept-all", "Native"),
        ("Absolute_vs_Native", "Absolute", "Native"),
    ]
    domain_boot_deltas: dict[tuple[str, str], np.ndarray] = {}

    for d in domains_present:
        m = (logicals == d)
        n_d = int(m.sum())
        by_domain[d] = {
            "N": n_d,
            "accuracy_percent": {arm: float(100.0 * vecs[arm][m].mean()) for arm in ARMS},
            "correct": {arm: int(vecs[arm][m].sum()) for arm in ARMS},
            "vs_native": {arm: pair_stats(vecs[arm][m], vecs["Native"][m]) for arm in ARMS if arm != "Native"},
            "Relative_vs_Accept-all": pair_stats(vecs["Relative"][m], vecs["Accept-all"][m]),
            "Relative_vs_Absolute": pair_stats(vecs["Relative"][m], vecs["Absolute"][m]),
        }
        for pname, a_arm, b_arm in pairs_to_boot:
            ca = vecs[a_arm][m]
            cb = vecs[b_arm][m]
            r = int(np.sum(ca & ~cb))
            h = int(np.sum(~ca & cb))
            probs = np.array([r / n_d, h / n_d, (n_d - r - h) / n_d], dtype=np.float64)
            counts = rng.multinomial(n_d, probs, size=draws)
            domain_boot_deltas[pname, d] = (counts[:, 0] - counts[:, 1]).astype(np.float64)

    def group_summary(group_domains: list[str]) -> dict:
        g_mask = np.isin(logicals, group_domains)
        n_g = int(g_mask.sum())
        pooled = {
            "N": n_g,
            "accuracy_percent": {arm: float(100.0 * vecs[arm][g_mask].mean()) for arm in ARMS},
            "correct": {arm: int(vecs[arm][g_mask].sum()) for arm in ARMS},
            "vs_native": {arm: pair_stats(vecs[arm][g_mask], vecs["Native"][g_mask]) for arm in ARMS if arm != "Native"},
            "Relative_vs_Accept-all": pair_stats(vecs["Relative"][g_mask], vecs["Accept-all"][g_mask]),
            "Relative_vs_Absolute": pair_stats(vecs["Relative"][g_mask], vecs["Absolute"][g_mask]),
        }
        macro_acc = {arm: float(np.mean([by_domain[d]["accuracy_percent"][arm] for d in group_domains])) for arm in ARMS}
        pooled_ci = {}
        macro_diff = {}
        for pname, a_arm, b_arm in pairs_to_boot:
            tot_net_draws = sum(domain_boot_deltas[pname, d] for d in group_domains)
            pooled_ci[pname] = np.percentile(100.0 * tot_net_draws / n_g, [2.5, 97.5]).tolist()
            macro_draws = np.mean([100.0 * domain_boot_deltas[pname, d] / by_domain[d]["N"] for d in group_domains], axis=0)
            pt = macro_acc[a_arm] - macro_acc[b_arm]
            macro_diff[pname] = {
                "delta_pp": float(pt),
                "paired_bootstrap_95ci_pp": np.percentile(macro_draws, [2.5, 97.5]).tolist(),
                "prob_positive": float(np.mean(macro_draws > 0.0)),
            }
        return {
            "domains": group_domains,
            "pooled": pooled,
            "pooled_bootstrap_95ci_pp": pooled_ci,
            "equal_domain_macro_accuracy_percent": macro_acc,
            "equal_domain_macro_differences": macro_diff,
        }

    return {
        "edit_positions": edit_totals,
        "groups": {
            "Official14": group_summary(ALL14),
            "U14M7": group_summary(U14M7),
            "Common6": group_summary(COMMON6),
        },
        "by_logical_dataset": by_domain,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--u14m-root", type=Path, required=True)
    ap.add_argument("--extra-root", type=Path, required=True)
    ap.add_argument("--eval14-manifest", type=Path, required=True)
    ap.add_argument("--official14-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0_all = time.time()
    gate("CUDAExecutionProvider" in ort.get_available_providers(), "CUDAExecutionProvider unavailable")
    providers = [("CUDAExecutionProvider", {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]

    meta = json.loads((args.model_dir / "meta.json").read_text())
    onnx_path = args.model_dir / "pimnet_t5_t10_rptcr_b64.onnx"
    gate(hashlib.sha256(onnx_path.read_bytes()).hexdigest() == meta["onnx_sha256"], "ONNX SHA256 mismatch")
    gate(abs(float(meta["tau"]) - FROZEN_TAU) < 1e-12, "Frozen tau mismatch in meta.json")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=providers)
    gate(sess.get_providers()[0] == "CUDAExecutionProvider", "ORT fell back to CPU")

    in_name = meta["inputs"]["images"]
    out_names = [meta["outputs"]["native_T5"], meta["outputs"]["sel_T5"]]
    batch_size = int(meta["batch_size"])
    vocab = list(meta["vocab"])
    eos_id = int(meta["eos_id"])
    slots = int(meta["slots"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Gate 1: 17,702-image Table 3 panel
        e14 = np.load(args.eval14_manifest, allow_pickle=False)
        gate(len(e14["uid"]) == 17702, "Eval14 row count != 17702")
        g_vecs, g_edits = evaluate_population(
            sess, in_name, out_names, batch_size, vocab, eos_id, slots,
            e14["uid"], e14["logical"], e14["physical"], e14["lmdb_index"],
            e14["image_sha256"], e14["target_sha256"], args.u14m_root, args.extra_root, pool, "GATE-17702"
        )
        tf_ref = {
            "Native": e14["pim_Native"],
            "Accept-all": e14["pim_Accept_all"],
            "Absolute": e14["pim_Absolute"],
            "Relative": e14["pim_Relative"],
        }
        gate_parity = {}
        for arm in ARMS:
            agree = float(np.mean(g_vecs[arm] == tf_ref[arm]))
            gate(agree >= 0.99, f"ONNX vs TF-CPU agreement below 99% on {arm}: {agree:.4f}")
            gate_parity[arm] = {
                "onnx_correct": int(g_vecs[arm].sum()),
                "tf_cpu_correct": int(tf_ref[arm].sum()),
                "per_image_agreement_rate": agree,
                "per_image_diffs": int(np.sum(g_vecs[arm] != tf_ref[arm])),
            }
        gate_summary = summarize_results(e14["logical"], g_vecs, g_edits, draws=10000)
        print("[GATE-17702 DONE]", json.dumps({
            "parity": gate_parity,
            "onnx_vs_native": gate_summary["groups"]["Official14"]["pooled"]["vs_native"],
            "onnx_Rel_vs_All": gate_summary["groups"]["Official14"]["pooled"]["Relative_vs_Accept-all"],
        }, indent=2), flush=True)

        # Full Official-14 (419,314 images)
        o14 = np.load(args.official14_manifest, allow_pickle=False)
        gate(len(o14["uid"]) == 419314, "Official14 row count != 419314")
        f_vecs, f_edits = evaluate_population(
            sess, in_name, out_names, batch_size, vocab, eos_id, slots,
            o14["uid"], o14["logical"], o14["physical"], o14["lmdb_index"],
            o14["image_sha256"], None, args.u14m_root, args.extra_root, pool, "FULL-419314"
        )
        archived_parity = {
            "Native_vs_archived_A0_agreement": float(np.mean(f_vecs["Native"] == o14["PIMNET_A0_correct"])),
            "Native_vs_archived_A0_diffs": int(np.sum(f_vecs["Native"] != o14["PIMNET_A0_correct"])),
            "Relative_vs_archived_K5_agreement": float(np.mean(f_vecs["Relative"] == o14["PIMNET_K5_correct"])),
            "Relative_vs_archived_K5_diffs": int(np.sum(f_vecs["Relative"] != o14["PIMNET_K5_correct"])),
        }
        full_summary = summarize_results(o14["logical"], f_vecs, f_edits, draws=10000)

    report = {
        "status": "COMPLETE_PIMNET_OFFICIAL14_ACCEPTANCE",
        "model": "PIMNet",
        "settings": {
            "T": 5,
            "K": 5,
            "absolute_eta_frozen": FROZEN_ETA,
            "relative_tau_frozen": FROZEN_TAU,
            "backend": f"ONNX Runtime {ort.__version__} CUDAExecutionProvider (FP32, TF32=0, B={batch_size})",
            "onnx_sha256": meta["onnx_sha256"],
            "checkpoint_data_sha256": meta["checkpoint_data_sha256"],
        },
        "gate_17702_table3": {
            "onnx_vs_tf_cpu_parity": gate_parity,
            "onnx_results": gate_summary["groups"]["Official14"],
        },
        "full_official14_419314": {
            "onnx_vs_archived_tf_cpu_parity": archived_parity,
            **full_summary,
        },
        "elapsed_seconds": round(time.time() - t0_all, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    npz_out = args.output.with_suffix(".per_image.npz")
    np.savez_compressed(
        npz_out,
        uid=o14["uid"],
        logical=o14["logical"],
        Native=f_vecs["Native"],
        Accept_all=f_vecs["Accept-all"],
        Absolute=f_vecs["Absolute"],
        Relative=f_vecs["Relative"],
    )
    print("=== PIMNET OFFICIAL-14 SUMMARY ===")
    print(json.dumps({
        "Official14_pooled": full_summary["groups"]["Official14"]["pooled"],
        "Official14_pooled_ci": full_summary["groups"]["Official14"]["pooled_bootstrap_95ci_pp"],
        "Official14_macro": full_summary["groups"]["Official14"]["equal_domain_macro_accuracy_percent"],
        "Official14_macro_diff": full_summary["groups"]["Official14"]["equal_domain_macro_differences"],
        "U14M7_pooled": full_summary["groups"]["U14M7"]["pooled"],
        "U14M7_macro": full_summary["groups"]["U14M7"]["equal_domain_macro_accuracy_percent"],
        "U14M7_macro_diff": full_summary["groups"]["U14M7"]["equal_domain_macro_differences"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
