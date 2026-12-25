# Changelog

## `0.2.1` (External Benchmark & Documentation Release)
- **Binary unchanged:** `bin/linux-x86_64/libgeo60.so` keeps the exact `v0.2.0` `SHA-256` digest (`c8a91f15e3aa1413edc1eddaf520174451f7e596bc1e78db68d11d9a00905c8a`, `417,872 B`).
- **Swedish Leaf external benchmark (`N = 1,125`, `15` classes × `75`):** Evaluated with `--otsu --invert --canvas 256` (`clipped_count = 0`) and archived in `results_swedish_leaf_v020.json`: `94.13%` LOO Top-1 (`Off` / `Conservative` / `Moderate`), `74.82%` `Off` / `75.14%` `Conservative` / `75.47%` `Moderate` Bullseye@150 (`18.54%` pruned in `Conservative`, `299` true-class vs. `3,400` impostors pruned out of Top-150), outperforming `Radial-128B` (`79.20%` / `51.75%`) and `FD-128B` (`78.76%` / `56.22%`).
- **External adapter updated (`eval_external_dataset.py`):** Added Swedish Leaf layout support (`l<class>nr<idx>.tif` and folder-per-class), deterministic Otsu binarization (`--otsu`), centered square canvas normalization (`--canvas`), `0`-clipping verification, `Radial-128B` baseline, and `Conservative vs. Off` Bullseye divergence reporting.
- **`README.md` aligned:** Promoted `v0.2.0` / `v0.2.1` At-a-Glance summary table with consistent latency multipliers, explicit `SoA Off` vs. `AoS Off` crossover note, and separated `[70..79]` desaturation vs. general encoder trade-offs.

## `0.2.0` (Branchless Kernel, Unaligned AVX2 Safety & Reproducible Benchmarks)
- **Binary updated:** `bin/linux-x86_64/libgeo60.so` (`417,872 B`, `SHA-256`: `c8a91f15e3aa1413edc1eddaf520174451f7e596bc1e78db68d11d9a00905c8a`). Keeps the exact same `8` exported C-ABI symbols as `v0.1.1` (linker version script applied; zero internal symbol leakage).
- **Branchless header-weight fusion:** Eliminated data-dependent branching inside the `weighted L1 SAD` hot loop (`N = 50,000` `real_mpeg7_planted`, `Off`, `taskset -c 0`: `398.34 µs` / `2,490.6 QPS` → `161.38 µs` / `6,110.3 QPS` end-to-end from mean, **`2.47×`**).
- **Unaligned AVX2 loads (`vmovdqu`):** Search and encode paths no longer fault on non-64B-aligned buffers (verified at offsets `{1, 8, 16, 32, 48}`). `64`-byte alignment (`AlignedBank`) remains recommended for cache-line performance.
- **Breaking descriptor change (bytes `[70..79]`):** Curvature-band gain was desaturated to avoid clipping sharp corners; **serialized `v0.1.1` descriptor banks must be re-encoded**.
- **Pruning semantics clarified:** `Conservative` is documented as a heuristic header gate rather than an exact L1 lower bound (see `BENCHMARKS_V020.md` for `MPEG-7` and `Kimia-99` behavior).
- **Reproducible benchmark suite added:** `BENCHMARKS_V020.md`, `results_v020.json`, `bench_50k_repro.py`, `eval_perturbations.py` (with non-clipped `512×512` rotation/scale tests), `eval_external_dataset.py` (`Kimia-99` external sanity check), and `soa_dram_crossover.c` (`~25%` survivors / `>= 75%` pruning required for DRAM `SoA` early-reject crossover).

## `0.1.1` (Documentation & Transparency Release)
- **Binary unchanged:** `bin/linux-x86_64/libgeo60.so` keeps the exact `v0.1.0` `SHA-256` digest (`01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a`).
- **Terminology cleanup:** Replaced legacy virtual-machine terminology across `README.md`, `include/geo60.h`, and `python/geo60.py` with `header-based early-reject filter` and `weighted L1 SAD kernel`.
- **Evolution & transparency:** Documented `512 B (MIT / Zenodo) → 128 B (Eval Binary)` continuity (integer SIMD, `60`-sector `Q15` tables, topology separation) and replacement of modular $\mathbb{Z}_{240}$ scoring.
- **Technical note & blackbox ablations:** Added `docs/GEO60_128B_TECH_NOTE.md` (~1 page) and `docs/ABLATION_128B.md` (`128B / 96B / 64B` prefix masking on `1,400` MPEG-7 masks, `RETR_CCOMP` solids/holes split, `p95` latencies).
- **Verified `N = 50,000` benchmarks:** Added `ci95` intervals, `Zernike 512 B` and `Geo60-512` ($\mathbb{Z}_{240}$) comparisons, and direct live `.so` `median` / `p95` / `QPS` measurements on AMD Ryzen 7 5700X across `Off`, `Conservative`, `Moderate`, and `Aggressive`.

## `0.1.0`
- Initial evaluation binary release (`libgeo60.so`, `include/geo60.h`, `python/geo60.py`, `examples/quickstart.py`).
