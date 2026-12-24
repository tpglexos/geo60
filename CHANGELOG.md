# Changelog

## `0.1.1` (Documentation & Transparency Release)
- **Binary unchanged:** `bin/linux-x86_64/libgeo60.so` keeps the exact `v0.1.0` `SHA-256` digest (`01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a`).
- **Terminology cleanup:** Replaced legacy virtual-machine terminology across `README.md`, `include/geo60.h`, and `python/geo60.py` with `header-based early-reject filter` and `weighted L1 SAD kernel`.
- **Evolution & transparency:** Documented `512 B (MIT / Zenodo) → 128 B (Eval Binary)` continuity (integer SIMD, `60`-sector `Q15` tables, topology separation) and replacement of modular $\mathbb{Z}_{240}$ scoring.
- **Technical note & blackbox ablations:** Added `docs/GEO60_128B_TECH_NOTE.md` (~1 page) and `docs/ABLATION_128B.md` (`128B / 96B / 64B` prefix masking on `1,400` MPEG-7 masks, `RETR_CCOMP` solids/holes split, `p95` latencies).
- **Verified `N = 50,000` benchmarks:** Added `ci95` intervals, `Zernike 512 B` and `Geo60-512` ($\mathbb{Z}_{240}$) comparisons, and direct live `.so` `median` / `p95` / `QPS` measurements on AMD Ryzen 7 5700X across `Off`, `Conservative`, `Moderate`, and `Aggressive`.

## `0.1.0`
- Initial evaluation binary release (`libgeo60.so`, `include/geo60.h`, `python/geo60.py`, `examples/quickstart.py`).
