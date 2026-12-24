#!/usr/bin/env python3
"""
bench_50k_repro.py — Reproducible N=50k Geo60 blackbox search benchmark.

Explicitly separates real dataset queries (when --dataset is provided) from
deterministic synthetic distractors (seed=2026) and never mixes synthetic
accuracy with real dataset accuracy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_REPO = Path(os.environ.get("GEO60_REPO", "."))
if str(DEFAULT_REPO / "python") not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO / "python"))

from geo60 import AlignedBank, Geo60, PRUNED_DISTANCE, PruneMode  # noqa: E402

MODE_MAP: Dict[str, PruneMode] = {
    "off": PruneMode.OFF,
    "conservative": PruneMode.CONSERVATIVE,
    "moderate": PruneMode.MODERATE,
    "aggressive": PruneMode.AGGRESSIVE,
}


def get_hw_metadata(geo: Geo60) -> Dict[str, str]:
    cpu_model = platform.processor() or "unknown"
    l3_cache = "unknown"
    governor = "unknown"
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("L3 cache:"):
                l3_cache = line.split(":", 1)[1].strip()
    except Exception:
        pass
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        try:
            governor = gov_path.read_text().strip()
        except Exception:
            pass
    return {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cpu_model": cpu_model,
        "l3_cache": l3_cache,
        "governor": governor,
        "avx2_enabled": str(geo.has_avx2),
        "lib_path": str(geo.lib_path),
    }


def load_mpeg7_npz(path: Path, geo: Geo60) -> Tuple[AlignedBank, np.ndarray]:
    """Load packed 256x256 MPEG-7 masks and encode with libgeo60 into a 64B-aligned bank."""
    d = np.load(path, allow_pickle=True)
    packed = d["masks_packed"]  # (1400, 256, 32)
    labels = d["labels"].astype(np.int32)
    n = packed.shape[0]
    descs = AlignedBank(n)
    assert descs.data.ctypes.data % 64 == 0
    for i in range(n):
        mask = np.unpackbits(packed[i], axis=1)
        assert descs.data[i].ctypes.data % 64 == 0
        geo.encode_128(mask, out=descs.data[i])
    return descs, labels


def build_synthetic_distractors(
    n: int,
    seed: int,
    base_descs: Optional[AlignedBank] = None,
) -> AlignedBank:
    """Generate deterministic 64-byte-aligned synthetic 128B distractors."""
    rng = np.random.default_rng(seed)
    bank = AlignedBank(n)
    assert bank.data.ctypes.data % 64 == 0
    if base_descs is not None and len(base_descs) > 0:
        idx = rng.integers(0, len(base_descs), size=n)
        bank.data[:] = base_descs.data[idx]
        # Perturb payload bytes [8:128] and lightly jitter header bytes [0:8]
        noise = rng.integers(-18, 19, size=(n, 120), dtype=np.int16)
        payload = bank.data[:, 8:].astype(np.int16) + noise
        bank.data[:, 8:] = np.clip(payload, 0, 255).astype(np.uint8)
        # Keep realistic hole-bucket / slot-0 distribution with small jitter
        hdr_noise = rng.integers(-3, 4, size=(n, 8), dtype=np.int16)
        bank.data[:, :8] = np.clip(bank.data[:, :8].astype(np.int16) + hdr_noise, 0, 255).astype(np.uint8)
    else:
        bank.data[:] = rng.integers(0, 256, size=(n, 128), dtype=np.uint8)
    return bank


def run_benchmark(
    geo: Geo60,
    bank: AlignedBank,
    queries: AlignedBank,
    modes: List[str],
    real_labels: Optional[np.ndarray] = None,
    query_indices: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    n_bank = len(bank)
    n_q = len(queries)
    assert bank.data.ctypes.data % 64 == 0
    assert queries.data.ctypes.data % 64 == 0
    results: Dict[str, dict] = {}

    # Warmup
    for _ in range(min(20, n_q)):
        assert queries.data[0].ctypes.data % 64 == 0
        geo.search_top1_128(queries.data[0], bank, prune_mode=PruneMode.CONSERVATIVE)

    for mode_name in modes:
        pm = MODE_MAP[mode_name]
        lat_us = np.empty(n_q, dtype=np.float64)
        best_idxs = np.empty(n_q, dtype=np.int64)
        best_dists = np.empty(n_q, dtype=np.uint32)

        t_total_0 = time.perf_counter_ns()
        for qi in range(n_q):
            q_row = queries.data[qi]
            assert q_row.ctypes.data % 64 == 0
            t0 = time.perf_counter_ns()
            idx, dist = geo.search_top1_128(q_row, bank, prune_mode=pm)
            t1 = time.perf_counter_ns()
            lat_us[qi] = (t1 - t0) / 1000.0
            best_idxs[qi] = idx
            best_dists[qi] = dist
        t_total_1 = time.perf_counter_ns()

        # Batch call to obtain exact pruned comparison count from C ABI
        _, _, pruned_total = geo.search_batch_128(queries, bank, k=1, prune_mode=pm)
        total_pairs = n_q * n_bank
        pruned_pct = (100.0 * pruned_total / total_pairs) if total_pairs > 0 else 0.0
        zero_hits = int(np.sum(best_dists >= PRUNED_DISTANCE))

        total_s = (t_total_1 - t_total_0) / 1e9
        qps = n_q / total_s if total_s > 0 else 0.0

        rec = {
            "mode": mode_name,
            "n_bank": n_bank,
            "n_queries": n_q,
            "mean_us": round(float(np.mean(lat_us)), 2),
            "median_us": round(float(np.median(lat_us)), 2),
            "p95_us": round(float(np.percentile(lat_us, 95)), 2),
            "qps": round(float(qps), 1),
            "zero_hits": zero_hits,
            "pruned_pct": round(float(pruned_pct), 2),
        }

        if real_labels is not None and query_indices is not None:
            # Real-gallery self-retrieval sanity check (only over planted real shapes)
            # Exclude self-match by checking top-2 via batch if needed, or exact index match when planted
            planted_hits = int(np.sum(best_idxs == query_indices))
            rec["real_exact_planted_match"] = f"{planted_hits}/{n_q}"

        results[mode_name] = rec
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Geo60 N=50k benchmark")
    ap.add_argument("--n", type=int, default=50000, help="Bank size")
    ap.add_argument("--queries", type=int, default=200, help="Number of queries")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    ap.add_argument("--dataset", type=str, default="", help="Optional path to mpeg7_masks_256_packed.npz")
    ap.add_argument("--modes", type=str, default="off,conservative,moderate", help="Comma-separated prune modes")
    ap.add_argument("--lib", type=str, default="", help="Optional path to libgeo60.so")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODE_MAP:
            raise ValueError(f"Unknown mode: {m}")

    geo = Geo60(lib_path=args.lib if args.lib else None)
    hw = get_hw_metadata(geo)
    rng = np.random.default_rng(args.seed)

    real_descs = None
    real_labels = None
    query_source = "synthetic_queries"
    query_indices = None

    if args.dataset:
        ds_path = Path(args.dataset)
        real_descs, real_labels = load_mpeg7_npz(ds_path, geo)
        bank = build_synthetic_distractors(args.n, args.seed, base_descs=real_descs)
        # Plant real dataset descriptors at the start of the bank so real queries
        # are tested separately from synthetic distractors
        n_real = min(len(real_descs), args.n)
        bank.data[:n_real] = real_descs.data[:n_real]
        q_idx = rng.choice(n_real, size=min(args.queries, n_real), replace=False)
        queries = AlignedBank(len(q_idx))
        queries.data[:] = real_descs.data[q_idx]
        assert queries.data.ctypes.data % 64 == 0
        query_indices = q_idx
        query_source = f"real_mpeg7_planted ({len(queries)} queries) + {args.n - n_real} synthetic_distractors"
    else:
        bank = build_synthetic_distractors(args.n, args.seed, base_descs=None)
        q_idx = rng.choice(args.n, size=min(args.queries, args.n), replace=False)
        queries = AlignedBank(len(q_idx))
        queries.data[:] = bank.data[q_idx]
        assert queries.data.ctypes.data % 64 == 0
        query_source = f"synthetic_only ({len(queries)} queries, {args.n} distractors)"

    res = run_benchmark(geo, bank, queries, modes, real_labels=real_labels, query_indices=query_indices)

    print("=== GEO60 N=50k REPRODUCIBLE BENCHMARK ===")
    print(f"Date UTC   : {hw['date_utc']}")
    print(f"CPU        : {hw['cpu_model']} | L3: {hw['l3_cache']} | Governor: {hw['governor']}")
    print(f"AVX2       : {hw['avx2_enabled']} | Lib: {hw['lib_path']}")
    print(f"Seed / Src : seed={args.seed} | {query_source}")
    print("-" * 86)
    print(f"{'Mode':<14} {'Mean(us)':>10} {'Median(us)':>12} {'p95(us)':>10} {'QPS':>10} {'ZeroHits':>10} {'Pruned%':>10}")
    print("-" * 86)
    for m in modes:
        r = res[m]
        print(
            f"{r['mode']:<14} {r['mean_us']:>10.2f} {r['median_us']:>12.2f} "
            f"{r['p95_us']:>10.2f} {r['qps']:>10.1f} {r['zero_hits']:>10d} {r['pruned_pct']:>9.2f}%"
        )

    if args.json_out:
        out_obj = {"hardware": hw, "seed": args.seed, "query_source": query_source, "results": res}
        Path(args.json_out).write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
