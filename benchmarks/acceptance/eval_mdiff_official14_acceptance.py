#!/usr/bin/env python3
"""Experiment B1: Full Official-14 (419,314 images, all 14 Table 2 benchmarks)
fixed-candidate acceptance rule comparison for MDiff4STR-B (T=5, K=4):
  Native vs. Accept-all vs. Absolute (eta=0.5290107727050781) vs. Relative (tau=0.8817490935325623).

Gate 1 first evaluates the exact 17,702-image Table 3 panel (EVAL14_BALANCED_2000, batch_size=64)
and enforces reproduction of Table 3 (Accept-all R=22/H=22, Absolute R=8/H=8, Relative R=12/H=2).
Full run then evaluates all 419,314 Official-14 images (batch_size=192 in canonical_order) and checks
parity against archived Table 2 MDIFF_BASE_correct and MDIFF_K4_correct vectors.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import string
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import lmdb
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

ASCII_ALNUM = set(string.ascii_letters + string.digits)
COMMON6 = ["IIIT5k", "SVT", "IC13_857", "IC15_1811", "SVTP", "CUTE80"]
U14M7 = ["Curve", "Multi-Oriented", "Artistic", "Contextless", "Salient", "Multi-Words", "General"]
ALL14 = COMMON6 + U14M7 + ["OST"]
ARMS = ["Native", "Accept-all", "Absolute", "Relative"]

EXPECTED_CONFIG_SHA256 = "8090bee558f74997ac419e42cf23fe6d7c287da66ee4ae609e34f5e3cbb9cc7c"
EXPECTED_CHECKPOINT_SHA256 = "3b23ecc56cf750a7661697e3d36c826ae35f25eb3457b43ff7880058b60b83cb"
BASE_SHAPES = {1: (64, 64), 2: (96, 48), 3: (112, 40), 4: (128, 32)}
SLOTS = 26
CLASSES = 95
SEED = 20260902

FROZEN_ETA = 0.5290107727050781
FROZEN_TAU = 0.8817490935325623


def gate(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError("GATE FAILED: " + msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def normalize_nfkd(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return "".join(c for c in s if c in ASCII_ALNUM).lower()


def normalize_target(raw: bytes | str) -> str:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    return "".join(c for c in str(raw) if c in ASCII_ALNUM).lower()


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


class RatioBucketDataset(Dataset):
    def __init__(self, positions: list[int], lmdb_indices: np.ndarray, sha256s: np.ndarray, path: Path, ratio: int) -> None:
        self.positions = positions
        self.lmdb_indices = [int(lmdb_indices[p]) for p in positions]
        self.sha256s = [str(sha256s[p]) for p in positions]
        self.path = str(path)
        self.ratio = int(ratio)
        self._env = None

    def __len__(self) -> int:
        return len(self.positions)

    def __getstate__(self) -> dict:
        d = dict(self.__dict__)
        d["_env"] = None
        return d

    def _get_env(self):
        if self._env is None:
            self._env = lmdb.open(self.path, max_readers=128, readonly=True, lock=False, readahead=False, meminit=False)
        return self._env

    def __getitem__(self, i: int):
        idx = self.lmdb_indices[i]
        with self._get_env().begin(write=False) as txn:
            payload = txn.get(("image-%09d" % idx).encode("ascii"))
        if payload is None:
            raise RuntimeError(f"Missing image index {idx} in {self.path}")
        if hashlib.sha256(payload).hexdigest() != self.sha256s[i]:
            raise RuntimeError(f"SHA256 mismatch at index {idx} in {self.path}")
        with Image.open(io.BytesIO(payload)) as im:
            rgb = im.convert("RGB")
            w, h = BASE_SHAPES[self.ratio]
            rgb = rgb.resize((w, h), resample=Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        return (tensor - 0.5) / 0.5, self.positions[i]


def bucket_and_targets(
    positions: list[int],
    lmdb_indices: np.ndarray,
    image_sha256s: np.ndarray,
    target_sha256s: np.ndarray | None,
    lmdb_path: Path,
) -> tuple[dict[int, list[int]], dict[int, str]]:
    groups: dict[int, list[int]] = {r: [] for r in BASE_SHAPES}
    targets: dict[int, str] = {}
    env = lmdb.open(str(lmdb_path), max_readers=64, readonly=True, lock=False, readahead=False, meminit=False)
    try:
        with env.begin(write=False) as txn:
            for g_pos in positions:
                idx = int(lmdb_indices[g_pos])
                payload = txn.get(("image-%09d" % idx).encode("ascii"))
                gate(payload is not None, f"Missing image index {idx} in {lmdb_path}")
                gate(hashlib.sha256(payload).hexdigest() == image_sha256s[g_pos], f"Image SHA256 drift at pos {g_pos}")
                wh = txn.get(("wh-%09d" % idx).encode("ascii"))
                if wh is not None:
                    wt, ht = wh.decode("utf-8").split("_")
                    w, h = float(wt), float(ht)
                else:
                    with Image.open(io.BytesIO(payload)) as im:
                        w, h = im.size
                ratio = max(1, min(4, round(float(w) / float(h))))
                groups[ratio].append(g_pos)

                raw_lbl = txn.get(("label-%09d" % idx).encode("ascii"))
                gate(raw_lbl is not None, f"Missing label index {idx} in {lmdb_path}")
                tgt = normalize_target(raw_lbl)
                if target_sha256s is not None:
                    gate(hashlib.sha256(tgt.encode("utf-8")).hexdigest() == target_sha256s[g_pos],
                         f"Target SHA256 drift at pos {g_pos}")
                targets[g_pos] = tgt
    finally:
        env.close()
    return groups, targets


def k4_readout_all_arms(decoder, memory: torch.Tensor, factual: torch.Tensor) -> dict[str, np.ndarray]:
    base_ids = factual.argmax(dim=-1)
    prepared = base_ids.clone()
    prepared[decoder.get_masked_indice_after_eos(prepared)] = int(decoder.mask_token_id)
    eos_mask = base_ids.eq(int(decoder.eos))
    eos_positions = eos_mask.to(torch.int64).argmax(dim=1)
    fallback = torch.full_like(eos_positions, int(base_ids.shape[1]) - 1)
    eos_positions = torch.where(eos_mask.any(dim=1), eos_positions, fallback)
    positions = torch.arange(base_ids.shape[1], device=base_ids.device).unsqueeze(0).expand_as(base_ids)
    active = positions.le((eos_positions + 1).clamp_max(base_ids.shape[1] - 1).unsqueeze(1))

    residue = positions.remainder(4)
    views = []
    for r in range(4):
        v = prepared.clone()
        v[active & residue.eq(r)] = int(decoder.mask_token_id)
        views.append(v)

    hidden = decoder.forward_decoding(
        torch.cat([memory] * 4, dim=0),
        torch.cat(views, dim=0),
        step_i=0,
    )
    probs = F.softmax(decoder.tgt_word_prj(hidden) / float(decoder.temperature), dim=-1).reshape(
        4, int(memory.shape[0]), SLOTS, CLASSES
    )
    selected = factual.clone()
    for r in range(4):
        assigned = active & residue.eq(r)
        selected[assigned] = probs[r][assigned]
    gate(bool(selected.isfinite().all().item()), "Non-finite MDiff4STR K4 posterior")

    q_cand, cand_ids = selected.max(dim=-1)
    q_inc = selected.gather(-1, base_ids.unsqueeze(-1)).squeeze(-1)
    gain = q_cand.clamp_min(1e-12).log() - q_inc.clamp_min(1e-12).log()
    cand_ids = torch.where(active, cand_ids, base_ids)
    gain = torch.where(active, gain, torch.full_like(gain, -float("inf")))

    base_np = base_ids.cpu().numpy()
    cand_np = cand_ids.cpu().numpy()
    act_np = active.cpu().numpy()
    gain_np = gain.cpu().numpy().astype(np.float32)
    qp_np = q_cand.cpu().numpy().astype(np.float32)

    elig = act_np & (cand_np != base_np) & (gain_np > 0.0)
    m_all = elig & (gain_np.astype(np.float64) > 0.0)
    m_abs = elig & (qp_np.astype(np.float64) > FROZEN_ETA)
    m_rel = elig & (gain_np.astype(np.float64) > FROZEN_TAU)
    return {
        "Native": base_np,
        "Accept-all": np.where(m_all, cand_np, base_np),
        "Absolute": np.where(m_abs, cand_np, base_np),
        "Relative": np.where(m_rel, cand_np, base_np),
        "edits_Accept-all": m_all.sum(axis=1),
        "edits_Absolute": m_abs.sum(axis=1),
        "edits_Relative": m_rel.sum(axis=1),
    }


def evaluate_population(
    model,
    native_fn,
    vocab: list[str],
    batch_size: int,
    workers: int,
    uids: np.ndarray,
    physicals: np.ndarray,
    lmdb_indices: np.ndarray,
    image_sha256s: np.ndarray,
    target_sha256s: np.ndarray | None,
    u14m_root: Path,
    extra_root: Path,
    label: str,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    n_total = len(uids)
    vecs = {arm: np.zeros(n_total, dtype=bool) for arm in ARMS}
    edit_totals = {"Accept-all": 0, "Absolute": 0, "Relative": 0}

    def decode_ids(row: np.ndarray) -> str:
        chars = []
        for idx in row:
            c = int(idx)
            if c == 0:
                break
            if 0 < c < len(vocab):
                chars.append(vocab[c])
        return normalize_nfkd("".join(chars))

    by_phys: dict[str, list[int]] = {}
    for pos, ph in enumerate(physicals.tolist()):
        by_phys.setdefault(ph, []).append(pos)

    done = 0
    t0 = time.time()
    with torch.inference_mode():
        for ph in sorted(by_phys):
            lmdb_path = resolve_lmdb(ph, u14m_root, extra_root)
            groups, targets = bucket_and_targets(
                by_phys[ph], lmdb_indices, image_sha256s, target_sha256s, lmdb_path
            )
            for ratio in sorted(groups):
                if not groups[ratio]:
                    continue
                ds = RatioBucketDataset(groups[ratio], lmdb_indices, image_sha256s, lmdb_path, ratio)
                loader = DataLoader(
                    ds, batch_size=batch_size, shuffle=False,
                    num_workers=workers, pin_memory=True, drop_last=False,
                )
                for images, g_positions in loader:
                    imgs_gpu = images.to("cuda", non_blocking=True)
                    memory = model.encoder(imgs_gpu).contiguous()
                    factual = native_fn(model.decoder, memory).terminal_probabilities
                    scored = k4_readout_all_arms(model.decoder, memory, factual)
                    for arm in ("Accept-all", "Absolute", "Relative"):
                        edit_totals[arm] += int(scored["edits_" + arm].sum())
                    g_pos_list = g_positions.tolist()
                    for k, g_pos in enumerate(g_pos_list):
                        tgt = targets[g_pos]
                        for arm in ARMS:
                            vecs[arm][g_pos] = (decode_ids(scored[arm][k]) == tgt)
                    done += len(g_pos_list)
                    if done % 20000 < len(g_pos_list) or done == n_total:
                        el = time.time() - t0
                        print(f"[{label}] {done}/{n_total} ({100*done/n_total:.1f}%) in {el:.1f}s ({done/max(el,1e-3):.0f} img/s)", flush=True)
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
    ap.add_argument("--openocr", type=Path, required=True)
    ap.add_argument("--latency-dir", type=Path, default=Path(__file__).resolve().parents[1] / "latency")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--u14m-root", type=Path, required=True)
    ap.add_argument("--extra-root", type=Path, required=True)
    ap.add_argument("--eval14-manifest", type=Path, required=True)
    ap.add_argument("--official14-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0_all = time.time()
    gate(torch.cuda.is_available(), "CUDA unavailable")
    gate(sha256_file(args.config) == EXPECTED_CONFIG_SHA256, "MDiff4STR config SHA256 mismatch")
    gate(sha256_file(args.checkpoint) == EXPECTED_CHECKPOINT_SHA256, "MDiff4STR checkpoint SHA256 mismatch")

    sys.path.insert(0, str(args.latency_dir.resolve()))
    sys.path.insert(0, str(args.openocr.resolve()))
    from openrec.modeling import BaseRecognizer
    from reference_trajectory import native_blc_k5_dual_readout

    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    arch = yaml.safe_load(args.config.read_text())["Architecture"]
    arch["Decoder"]["out_channels"] = 97
    model = BaseRecognizer(arch).eval().to("cuda")
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu")["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    model.decoder.sample_k = 0

    vocab = ["</s>"] + (args.openocr / "tools/utils/EN_symbol_dict.txt").read_text().splitlines()
    gate(len(vocab) == CLASSES, f"Vocab size mismatch: {len(vocab)} != {CLASSES}")

    # Gate 1: 17,702-image Table 3 panel (batch_size=64 matching run_mdiff_visibility.py)
    e14 = np.load(args.eval14_manifest, allow_pickle=False)
    gate(len(e14["uid"]) == 17702, "Eval14 row count != 17702")
    g_vecs, g_edits = evaluate_population(
        model, native_blc_k5_dual_readout, vocab, 64, args.workers,
        e14["uid"], e14["physical"], e14["lmdb_index"], e14["image_sha256"], e14["target_sha256"],
        args.u14m_root, args.extra_root, "GATE-17702"
    )
    arch_ref = {
        "Native": e14["mdiff_Native"],
        "Accept-all": e14["mdiff_Accept_all"],
        "Absolute": e14["mdiff_Absolute"],
        "Relative": e14["mdiff_Relative"],
    }
    gate_parity = {}
    for arm in ARMS:
        diffs = int(np.sum(g_vecs[arm] != arch_ref[arm]))
        agree = float(np.mean(g_vecs[arm] == arch_ref[arm]))
        gate(agree >= 0.999, f"MDiff4STR Table-3 parity drift on {arm}: {diffs} diffs ({agree:.6f})")
        gate_parity[arm] = {
            "observed_correct": int(g_vecs[arm].sum()),
            "archived_table3_correct": int(arch_ref[arm].sum()),
            "per_image_diffs": diffs,
            "per_image_agreement_rate": agree,
        }
    gate_summary = summarize_results(e14["logical"], g_vecs, g_edits, draws=10000)
    print("[GATE-17702 DONE]", json.dumps({
        "parity": gate_parity,
        "vs_native": gate_summary["groups"]["Official14"]["pooled"]["vs_native"],
    }, indent=2), flush=True)

    # Full Official-14 (419,314 images, batch_size=192 matching run_canonical18_inference.py)
    o14 = np.load(args.official14_manifest, allow_pickle=False)
    gate(len(o14["uid"]) == 419314, "Official14 row count != 419314")
    f_vecs, f_edits = evaluate_population(
        model, native_blc_k5_dual_readout, vocab, 192, args.workers,
        o14["uid"], o14["physical"], o14["lmdb_index"], o14["image_sha256"], None,
        args.u14m_root, args.extra_root, "FULL-419314"
    )
    archived_parity = {
        "Native_vs_archived_BASE_diffs": int(np.sum(f_vecs["Native"] != o14["MDIFF_BASE_correct"])),
        "Native_vs_archived_BASE_agreement": float(np.mean(f_vecs["Native"] == o14["MDIFF_BASE_correct"])),
        "Relative_vs_archived_K4_diffs": int(np.sum(f_vecs["Relative"] != o14["MDIFF_K4_correct"])),
        "Relative_vs_archived_K4_agreement": float(np.mean(f_vecs["Relative"] == o14["MDIFF_K4_correct"])),
    }
    gate(archived_parity["Native_vs_archived_BASE_agreement"] >= 0.999,
         f"Full Official14 BASE parity drift: {archived_parity}")
    gate(archived_parity["Relative_vs_archived_K4_agreement"] >= 0.999,
         f"Full Official14 K4 parity drift: {archived_parity}")

    full_summary = summarize_results(o14["logical"], f_vecs, f_edits, draws=10000)

    report = {
        "status": "COMPLETE_MDIFF4STR_OFFICIAL14_ACCEPTANCE",
        "model": "MDiff4STR",
        "settings": {
            "T": 5,
            "K": 4,
            "absolute_eta_frozen": FROZEN_ETA,
            "relative_tau_frozen": FROZEN_TAU,
            "backend": f"PyTorch {torch.__version__} CUDA ({torch.cuda.get_device_name(0)}, FP32, TF32=0, deterministic)",
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        },
        "gate_17702_table3": {
            "parity_vs_table3": gate_parity,
            "results": gate_summary["groups"]["Official14"],
        },
        "full_official14_419314": {
            "parity_vs_archived_table2": archived_parity,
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
    print("=== MDIFF4STR OFFICIAL-14 SUMMARY ===")
    print(json.dumps({
        "archived_parity": archived_parity,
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
