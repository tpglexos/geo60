# `geo60` (`v0.2.0`) — 128-Byte Fixed-Point Geometric Engine (Evaluation Binary)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25589203.svg)](https://doi.org/10.5281/zenodo.25589203)

**Zero-dependency, 100% CPU, 128-byte fixed-point geometric shape encoder and AVX2 SIMD matcher distributed as a precompiled evaluation shared library (`libgeo60.so`) with a C ABI and Python bindings.**

- **Compact 2-Cache-Line Descriptor (`128 B`):** Every binary silhouette compiles into an opaque **`128 B`** descriptor (`6.10 MiB` for a `50,000`-shape catalog — `4×` smaller than `512 B` descriptors; `64`-byte alignment via `AlignedBank` is recommended for cache-line efficiency, while `v0.2.0` `vmovdqu` loads also tolerate unaligned buffers).
- **100% CPU, Zero GPU, Zero External Dependencies:** Runs natively on Linux `x86_64` CPUs with pure integer/fixed-point arithmetic (`0` floating-point ops in matching), branchless header-weight fusion, and runtime-dispatched AVX2 SIMD (`_mm256_sad_epu8`) + bit-exact scalar fallback.
- **Header-Based Early-Reject Filter (`PruneMode`):** Supports `Off`, `Conservative`, `Moderate`, and `Aggressive` symmetric candidate filtering on header metadata before running the weighted L1 SAD kernel (`Conservative` is a heuristic header gate, not an exact L1 lower bound).
- **Evaluation Binary Distribution:** Shipped as a stripped native binary (`bin/linux-x86_64/libgeo60.so`, `SHA-256` anchored below) exposing the 8 documented C ABI symbols in [`include/geo60.h`](include/geo60.h). This allows independent blackbox verification of accuracy and latency on another `x86_64` machine, **but does not allow auditing the encoder source code** (see [`LICENSE`](LICENSE)).

### `v0.2.0` / `v0.2.1` At-a-Glance (`taskset -c 0`, AMD Ryzen 7 5700X)

*(Note: `v0.2.1` keeps the `v0.2.0` binary `c8a91f15...` unchanged and adds the `Swedish Leaf` external evaluation and adapter.)*

| Benchmark | `v0.1.1` (`01c649...`) | `v0.2.0` (`c8a91f...`) | Notes |
|---|---:|---:|---|
| `50k real_mpeg7_planted` (`Off`, e2e mean) | `398.34 µs` (`2,490.6 QPS`) | **`161.38 µs` (`6,110.3 QPS`)** | **`2.47×` mean latency** (`2.45×` e2e QPS) from branchless header-weight fusion (not `vmovdqu`, which ensures unaligned safety) |
| `50k real_mpeg7_planted` (`Conservative`, 31.58% pruned) | `383.46 µs` (`2,590.0 QPS`) | **`218.37 µs` (`4,529.7 QPS`)** | **`1.76×` mean latency** (`1.75×` e2e QPS) |
| `50k synthetic_only` (`Off`, e2e mean) | `187.35 µs` (`5,266.5 QPS`) | **`160.98 µs` (`6,122.2 QPS`)** | **`1.16×` mean latency** (runs with zero external datasets) |
| Out-of-L3 `AoS 1M` (`122.07 MiB`, `Off`) | `8,402.01 µs` med (`118.3 QPS`) | **`4,369.11 µs` med (`225.9 QPS`)** | **`1.92×` median latency** (`4,424.90 µs` mean) |
| `SoA` DRAM Crossover (`N = 500k`, `soa_dram_crossover.c`) | — | **`~25%` survivors (`>= 75%` pruning)** | Measured vs. linear **`SoA Off`** (`1,835.29 µs/q`), not `AoS Off` (`2,272.56 µs` mean) |
| `MPEG-7` (`1,400` shapes, `Off` / `Cons`) | `97.29%` Top-1 · `80.49% / 80.60%` | `97.29%` Top-1 · `80.43% / 80.52%` | `Radial-128B` `88.93% / 56.68%` · `FD-128B` `79.00% / 50.65%` (recorded in [`BENCHMARKS_V020.md`](BENCHMARKS_V020.md)) |
| `Swedish Leaf` (`1,125` shapes, `15` cls, `0` clipped) | — | **`94.13%` Top-1 · `74.82% / 75.14%`** | `eval_external_dataset.py --otsu --invert --canvas 256` ([`results_swedish_leaf_v020.json`](results_swedish_leaf_v020.json)); `Cons` prunes `18.54%` (`299` true-class vs. `3,400` impostors out of Top-150); vs. `Radial-128B` `79.20% / 51.75%` · `FD-128B` `78.76% / 56.22%` |
| `Kimia-99` external sanity check (`99` shapes, `9` cls) | `98.99%` Top-1 · `97.15% / 97.25%` | `98.99%` Top-1 · `97.06% / 97.15%` | vs. `FD-128B` `80.81% / 77.23%` |

**`[70..79]` Desaturation Trade-Offs (`v0.1.1 → v0.2.0`):** `MPEG-7` Bullseye `80.49% → 80.43%` (`Off`) / `80.60% → 80.52%` (`Conservative`); `Kimia-99` Bullseye `97.15% → 97.06%` (`Off`) / `97.25% → 97.15%` (`Conservative`); `rot_53_scale_1.4` (`512×512`, `0/1400` clipped) **`94.29% → 95.71%`** (`SelfMed 107.5 → 98.0`); `occlude_20pct` (`N = 140`) **`52.86% → 57.14%`**.

**General Encoder Changes (`v0.1.1 → v0.2.0`):** `encode()` `256×256` median (`taskset -c 0`, `120` masks) `209.63 → 247.29 µs` (`+18.0%`).

*(Note: External datasets — `MPEG-7`, `Kimia-99`, `Swedish Leaf` — are **not** bundled in this repository; only `synthetic_only` and `soa_dram_crossover.c` run without additional downloads.)*

---

## Evolution: `512B` (MIT / Zenodo) → `128B` (Eval Binary `v0.2.0`)

The Zenodo DOI for `geo60` is pinned to the historical **`512 B`** (`MIT`) benchmark snapshot archived in [`geo60-discrete-benchmark`](https://github.com/tpglexos/geo60-discrete-benchmark). `geo60 v0.2.0` (`128 B`) updates the `128 B` evaluation binary (`SHA-256: c8a91f15e3aa1413edc1eddaf520174451f7e596bc1e78db68d11d9a00905c8a`, `417,872 B`, keeping the exact same `8` C-ABI symbols) with branchless header-weight fusion, unaligned-safe AVX2 loads (`vmovdqu`, verified on offsets `{1, 8, 16, 32, 48}`), and a reproducible benchmark suite (`BENCHMARKS_V020.md`):

- **Compatibility Notice (`v0.1.1 → v0.2.0`):** `v0.2.0` changes `10` bytes (`[70..79]`, desaturated gain in the curvature band to prevent sharp-corner saturation) relative to `v0.1.1`. **Descriptor banks serialized with `v0.1.1` must be re-encoded for `v0.2.0`.**
- **Kept from `512 B`:** 100% integer SIMD matching (`0` floats at match time), `60`-sector angular contour discretization with compile-time `Q15` trigonometric tables, and explicit separation of hole/topology cues from boundary harmonics.
- **Replaced / Abandoned:** The modular cyclic $\mathbb{Z}_{240}$ scoring used in `512 B` was **abandoned** and replaced by canonicalized Base-60 complex DFT harmonics, radial/SDF rings, and a block-weighted `u8` L1 SAD kernel with header-based early-reject filtering.
- **Why `128 B` is an evaluation binary:** Kept under a proprietary evaluation license to protect the encoder design while still letting third parties benchmark accuracy, pruning, and `x86_64` latency directly against `libgeo60.so`.
- **Transparency contrast:** While the `128 B` encoder here is distributed as a closed evaluation binary, the `Q8` spatial geometry kernels of `optic-nerve v1.4.0` ([`github.com/tpglexos/optic-nerve`](https://github.com/tpglexos/optic-nerve), `benchmarks_q8/core_q8/`) are open-source under MIT and auditable by AST (`0` floats, `0` `/` divisions, `0` `sqrt`).

Further documentation:
- [`BENCHMARKS_V020.md`](BENCHMARKS_V020.md) — Current `v0.2.0` vs. `v0.1.1` comparative benchmarks, non-clipped rotations, `AoS` `50k..1M`, `SoA` DRAM crossover, and `Kimia-99` sanity check (`results_v020.json`).
- [`docs/GEO60_128B_TECH_NOTE.md`](docs/GEO60_128B_TECH_NOTE.md) — 1-page conceptual architecture note, shared invariants, and known audit limits.
- [`docs/ABLATION_128B.md`](docs/ABLATION_128B.md) — Historical `v0.1.1` blackbox ablations (pruning modes + external prefix masking).

---

## Package Contents & Binary Anchor

| Artifact | Purpose |
|---|---|
| `bin/linux-x86_64/libgeo60.so` | Stripped, LTO-compiled evaluation shared library (`417,872 B`, 8 exported C ABI symbols) |
| `include/geo60.h` | Public C99/C++ ABI header (`GEO60_BYTECODE_LEN = 128`, `Geo60Bytecode`, `Geo60PruneMode`) |
| `python/geo60.py` | `ctypes` + `numpy` Python bindings (`Geo60`, `AlignedBank`, `PruneMode`) |
| `examples/quickstart.py` | Standalone rotation/scale invariance & latency smoke test |
| `BENCHMARKS_V020.md` / `results_v020.json` | Reproducible `v0.2.0` vs. `v0.1.1` benchmark report and raw JSON measurements |
| `bench_50k_repro.py` / `eval_*.py` / `soa_dram_crossover.c` | Standalone reproducible benchmark, perturbation, external dataset, and `SoA` DRAM scripts |
| `docs/GEO60_128B_TECH_NOTE.md` | 1-page technical note (conceptual layout, `512B → 128B` delta, limits) |
| `docs/ABLATION_128B.md` | Historical `v0.1.1` blackbox ablation results and external replication checklist |
| `LICENSE` | Proprietary Evaluation License (permits benchmarking & blackbox auditing; prohibits reverse engineering / unlicensed commercial deployment) |

- **Binary Artifact:** `bin/linux-x86_64/libgeo60.so` (`linux-x86_64`, glibc)
- **SHA-256 Digest (`v0.2.0`):** `c8a91f15e3aa1413edc1eddaf520174451f7e596bc1e78db68d11d9a00905c8a`
- **Historical `v0.1.0` / `v0.1.1` SHA-256:** `01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a`

---

## Quickstart (Linux `x86_64`)

### Python (`ctypes` + `numpy`)

```bash
pip install numpy
python3 examples/quickstart.py
```

```python
from python.geo60 import Geo60, PruneMode

# Loads bin/linux-x86_64/libgeo60.so automatically (or set GEO60_LIB_PATH)
engine = Geo60()
bank = engine.encode_bank([mask_0, mask_1, mask_2])
query = engine.encode_128(query_mask)

best_idx, best_dist = engine.search_top1_128(query, bank, prune_mode=PruneMode.CONSERVATIVE)
indices, dists, pruned = engine.search_batch_128(queries, bank, k=40, prune_mode=PruneMode.CONSERVATIVE)
```

### C / C++ (`include/geo60.h`)

```c
#include "geo60.h"

Geo60Bytecode query, bank[N];
geo60_encode_128(mask_ptr, width, height, &query);

uint32_t best_dist = 0;
int64_t best_idx = geo60_search_top1_128(
    &query, bank, N, GEO60_PRUNE_CONSERVATIVE, &best_dist
);
```

```bash
gcc -O3 -Iinclude your_app.c -Lbin/linux-x86_64 -lgeo60 -Wl,-rpath,'$ORIGIN/bin/linux-x86_64' -o your_app
```

---

## Benchmarks Summary (`v0.2.0` + Historical `v0.1.1` Baseline)

### 0. `v0.2.0` Highlights (`taskset -c 0`, AMD Ryzen 7 5700X — see [`BENCHMARKS_V020.md`](BENCHMARKS_V020.md))

- **`N = 50,000` `real_mpeg7_planted` (`200` queries + `48,600` distractors, `seed = 2026`):**
  - `Off`: **`161.38 µs`** mean (`159.74 µs` median) · **`6,110.3 QPS` e2e** (**`2.47×`** vs. `v0.1.1` `398.34 µs` / `2,490.6 QPS`)
  - `Conservative`: **`218.37 µs`** mean · **`4,529.7 QPS` e2e** (`31.58%` pruned)
  - `Moderate`: **`231.12 µs`** mean · **`4,281.7 QPS` e2e** (`44.57%` pruned)
- **`N = 50,000` `synthetic_only` (`Off`):** **`160.98 µs`** mean · **`6,122.2 QPS` e2e**.
- **Out-of-L3 `AoS` `1M` (`122.07 MiB`, `Off`):** **`4,424.90 µs`** mean (`4,369.11 µs` median) · **`225.9 QPS` e2e** (`1.91×` vs. `v0.1.1`).
- **`SoA` DRAM Crossover (`N = 500,000`, `soa_dram_crossover.c`):** observed crossover at **`~25%` survivors** (`25.03%` = `1.01×`, `30.02%` = `0.91×`), meaning an `SoA` header filter in DRAM must **prune `>= 75%`** of the bank to beat sequential `Off` scanning.
- **External Sanity Check (`Kimia-99`, `99` shapes, `9` classes):** **`98.99%`** LOO Top-1 (`Off`, `Conservative`, `Moderate`), `97.06%` `Off` / `97.15%` `Conservative` Bullseye (vs. `FD-128B` `80.81%` / `77.23%`).

### 1. Historical `v0.1.1` (`01c649...`) Retrieval Accuracy: `1,400` Shapes vs. `N = 50,000` Scale

All `N = 50,000` numbers below use the historical `v0.1.1` / `v4.1` protocol (`1,400` MPEG-7 CE-Shape-1 leave-one-out queries + `48,600` deterministic glyph distractors, `seed = 2026`), so `Geo60 128B` and `Zernike Multi-Scale int8 L1 (512 B)` are directly comparable (`Top-1 LOO` and `Bullseye R@40`). Adding `48,600` distractors causes the expected retrieval drop from `80.62%` (`1,400` shapes) to `63.22%` (`N = 50,000`).

| Method / Mode | Bytes (`50k` RAM) | Enc (`µs` med) | `1,400` LOO | `1,400` Bullseye@40 | `1,400` Solids | `1,400` Holes | `N=50k` Std LOO | `N=50k` Std Bullseye@40 | `N=50k` Hole-Free LOO | `N=50k` Hole-Free Bullseye@40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `geo60` (`Prune=Off`) | 128 B (`6.10 MiB`) | 588.1 | 97.29% | 80.50% | 97.53% | 92.79% | 93.07% | 63.13% | 91.86% | 60.75% |
| **`geo60` (`Prune=Conservative`)** | **128 B (`6.10 MiB`)** | **588.1** | **97.29%** | **80.62%** | **97.53%** | **92.79%** | **93.07%** `[0.9043, 0.9543]` | **63.22%** `[0.5746, 0.6928]` | **91.93%** `[0.8850, 0.9493]` | **60.89%** `[0.5488, 0.6705]` |
| `geo60` (`Prune=Aggressive`) | 128 B (`6.10 MiB`) | 588.1 | 96.43% | 75.05% | 97.35% | 91.15% | 92.71% | 61.08% | 91.00% | 59.47% |
| `Zernike Multi-Scale int8 L1` | 512 B (`24.4 MiB`) | 2,275.0 | 95.07% | 74.77% | 94.79% | 91.80% | 90.43% | 60.56% | 88.64% | 54.67% |
| `Geo60-512` ($\mathbb{Z}_{240}$ `u8`, Zenodo) | 512 B (`24.4 MiB`) | 1,410.0 | 93.93% | 66.70% | 94.06% | 88.85% | 88.00% | 53.10% | 85.36% | 49.94% |
| `Geo60-128` (strided `::4`, `u8`) | 128 B (`6.10 MiB`) | — | — | — | — | — | 85.07% | 50.21% | 82.57% | 46.85% |
| `Fourier 2D int8` | 64 B (`3.05 MiB`) | 309.0 | 94.07% | 72.66% | 94.25% | 92.79% | 84.50% | 47.22% | 84.79% | 49.31% |

*(Historical `v0.1.1` encoding contexts: **`588.07 µs`** median / **`820.83 µs` `p95`** / `1,700.5` shapes/s on 1 core for standardized `256×256` MPEG-7 masks; **`761.93 µs`** in-Rust / **`792.27 µs`** FFI median across `1,919` mixed-size masks [MPEG-7 + Kimia-99 + Rot+Jitter]; **`255.4 µs/mask`** amortized Python-loop throughput on `1,400` MPEG-7 masks in the local blackbox ablation run. Note on `1,400` Solids/Holes: `97.53% / 92.79%` comes from evaluating isolated `1,095×1,095` solid and `305×305` hole sub-matrices under `count_holes_and_euler`, distinct from the full `1,400`-shape `RETR_CCOMP` split [`97.86% / 95.68%`] in [`docs/ABLATION_128B.md`](docs/ABLATION_128B.md). For `v0.2.0` `128×128 / 256×256 / 512×512` `encode()` timings, see [`BENCHMARKS_V020.md`](BENCHMARKS_V020.md).)*

### 2. Historical `v0.1.1` (`01c649...`) Pruning Speed Trade-Off (`N = 1,400` L2 vs. `N = 50,000` L3)

Historical measurements on the `v0.1.1` binary (`01c649...`, `qn=100`, 40 warmup, 5-run median) — see [`BENCHMARKS_V020.md`](BENCHMARKS_V020.md) for the `v0.2.0` branchless timings. At `N = 50,000` (`6.104 MiB`, L3-resident) on `v0.1.1`, **`Conservative` was `12.5%` slower than `Off`** on Standard (`361.81` vs. `316.74 µs/q`) because scalar header-branch overhead outweighed partial SIMD savings in L3. **`Aggressive`** improved median latency by **`+18.0%`** on Standard (`268.47` vs. `316.74 µs/q`), **but worsened `p95` (`351.02` vs. `333.09 µs/q`)** and dropped **`-2.14 pp` `Bullseye R@40`** vs. `Conservative` (`-5.54 pp` on `N = 1,400`):

| Catalog (`RAM`) | `PruneMode` | Pruned | Top-1 Latency (`µs/q`) | `p95` Latency (`µs/q`) | Throughput (`QPS`, 1-core) |
|---|---|---:|---:|---:|---:|
| `N = 1,400` (`175 KiB`, L2, 5-run med) | `Off` | 0.00% | `11.69` | `14.48` | `85,536` |
| `N = 1,400` (`175 KiB`, L2, 5-run med) | `Conservative` | 30.04% | `12.28` | `13.45` | `81,433` |
| `N = 1,400` (`175 KiB`, L2, 5-run med) | `Moderate` | 42.77% | `12.03` | `13.16` | `83,091` |
| `N = 1,400` (`175 KiB`, L2, 5-run med) | `Aggressive` | 67.13% | `11.50` | `12.79` | `86,957` |
| `N = 50,000` Standard (`6.104 MiB`, L3, live `.so`) | `Off` | 0.00% | `316.74` | `333.09` | `3,157.2` |
| `N = 50,000` Standard (`6.104 MiB`, L3, live `.so`) | `Conservative` | 27.19% | `361.81` | `394.15` | `2,763.9` |
| `N = 50,000` Standard (`6.104 MiB`, L3, live `.so`) | `Moderate` | 46.69% | `366.67` | `393.24` | `2,727.2` |
| `N = 50,000` Standard (`6.104 MiB`, L3, live `.so`) | `Aggressive` | 76.33% | `268.47` | `351.02` | `3,724.8` |
| `N = 50,000` Hole-Free (`6.104 MiB`, L3, live `.so`) | `Off` | 0.00% | `223.52` | `251.13` | `4,473.9` |
| `N = 50,000` Hole-Free (`6.104 MiB`, L3, live `.so`) | `Conservative` | 25.51% | `292.78` | `450.67` | `3,415.5` |
| `N = 50,000` Hole-Free (`6.104 MiB`, L3, live `.so`) | `Moderate` | 43.99% | `300.62` | `348.93` | `3,326.5` |
| `N = 50,000` Hole-Free (`6.104 MiB`, L3, live `.so`) | `Aggressive` | 69.38% | `294.39` | `329.20` | `3,396.9` |

---

## License

Copyright (c) 2026 Tomás Perez Gorojovsky — All Rights Reserved.  
Distributed under the **Geo60 Proprietary Evaluation License** ([`LICENSE`](LICENSE)): free for downloading, execution, and independent blackbox benchmarking/auditing; reverse engineering, decompilation, and unlicensed commercial deployment are prohibited.
