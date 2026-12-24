# Historical Blackbox Ablation (`geo60 v0.1.1`)

> **Historical Note:** The tables below were measured on the historical `v0.1.1` binary (`SHA-256: 01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a`). For current `v0.2.0` (`c8a91f15...`) benchmarks, perturbations, and `AoS`/`SoA` scaling, see [`../BENCHMARKS_V020.md`](../BENCHMARKS_V020.md).

## 1. Empirical Ablations on Sealed `v0.1.1` `libgeo60.so` (`N = 1,400` MPEG-7 Masks)

Measured directly against `bin/linux-x86_64/libgeo60.so` (`SHA-256: 01c64946...`) on `1,400` standardized `256×256` MPEG-7 binary masks (`1,030` solids / `370` with holes via `cv2.findContours(RETR_CCOMP)`). Search latencies below use **2 warmup rounds + median of 5 runs** (`200` queries per run). Prefix-masking rows zero out bytes externally in the `AlignedBank` buffer before calling `geo60_pairwise_matrix_128` / `geo60_search_top1_128`.

| Variant | MPEG-7 LOO | Bullseye@40 | Solids (`1,030`) | Holes (`370`) | Pruned | Median (`µs/q`) | `p95` (`µs/q`) | `QPS` (1-core) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full 128B (Prune=Off)` | 97.29% | 80.49% | 97.86% | 95.68% | 0.00% | 11.69 | 14.48 | 85,536 |
| `Full 128B (Prune=Conservative)` | 97.29% | 80.60% | 97.86% | 95.68% | 30.04% | 12.28 | 13.45 | 81,433 |
| `Full 128B (Prune=Moderate)` | 97.21% | 80.26% | 97.77% | 95.68% | 42.77% | 12.03 | 13.16 | 83,091 |
| `Full 128B (Prune=Aggressive)` | 96.43% | 75.06% | 97.48% | 93.51% | 67.13% | 11.50 | 12.79 | 86,957 |
| `96B Prefix [96..127]=0 (Off)` | 96.79% | 78.79% | 97.18% | 95.68% | 0.00% | 11.77 | 12.07 | 84,962 |
| `96B Prefix [96..127]=0 (Conservative)` | 96.79% | 78.91% | 97.18% | 95.68% | 30.04% | 12.21 | 13.41 | 81,900 |
| `64B Prefix [64..127]=0 (Off)` | 95.93% | 76.88% | 96.02% | 95.68% | 0.00% | 11.70 | 12.25 | 85,470 |
| `64B Prefix [64..127]=0 (Conservative)` | 95.93% | 76.99% | 96.02% | 95.68% | 30.04% | 12.18 | 13.50 | 82,068 |
| Encoder sub-block weight removal / header-only match | `N/A — requires encoder rebuild` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |

**Key empirical observations:**
- **L2 cache residency (`1,400 × 128 B = 175 KiB`):** The entire bank fits in L2 cache, so `Conservative` (`12.28 µs/q`) is slightly slower than `Off` (`11.69 µs/q`), and the previous single-run spike on `64B Prefix (Conservative)` disappeared after warmup (`12.18 µs/q` median across 5 runs).
- **Hole vs. solid localization:** `Holes (370)` stayed constant at **`95.68%` (`354/370`)** even when `[64..127]` was zeroed, whereas `Solids (1,030)` dropped **`97.86% → 97.18% → 96.02%`**, confirming that hole/topology cues live in the first `64 B` cache line while fine contour/SDF features in `[64..127]` primarily refine solid shapes.
- **Encode context:** Amortized Python-loop encoding across `1,400` MPEG-7 masks in this run was `255.4 µs/mask` (vs. `588.07 µs` 1-core per-mask median / `820.83 µs p95` in `bench_50k_report.json` and `761.93 / 792.27 µs` across `1,919` mixed-size masks).

---

## 2. External Replication & Checklist

### Environment Checklist
- **OS / Arch:** Linux `x86_64` (AVX2 recommended; scalar fallback included)
- **Tools:** `python3` (`>= 3.10`), `numpy`, `gcc` (optional, for C ABI test)
- **Binary Integrity Check:**
  ```bash
  sha256sum bin/linux-x86_64/libgeo60.so
  # Expected: 01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a
  ```

### Smoke & C ABI Sanity Check
Run from the repository root to verify `libgeo60.so`, AVX2 dispatch, and rotation/scale sanity:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/quickstart.py
```

### Benchmark Packaging Note
Full replication of `N = 1,400` and `N = 50,000` benchmarks requires a future decoupled `bench/bench_eval.py` (currently omitted because internal scripts import sandbox helpers and local dataset paths).
