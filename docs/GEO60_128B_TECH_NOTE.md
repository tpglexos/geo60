# Technical Note: `geo60` 128-Byte Fixed-Point Descriptor

## 1. Problem & Design Constraints
- **Target:** Binary silhouette retrieval at `N = 50,000+` shapes on commodity CPUs without GPU, external runtime dependencies, or floating-point matching.
- **Memory & Cache Budget:** Each descriptor is fixed at `128 B` (spanning two `x86_64` cache lines), keeping a `50,000`-shape catalog at `6.10 MiB` (L3-resident on modern desktop CPUs). `64 B` alignment (`AlignedBank`) is **recommended** for cache-line efficiency; since `v0.2.0`, AVX2 loads (`vmovdqu`) also tolerate unaligned pointers without faulting.
- **Binary Interface:** Exposed via 8 C ABI symbols in `include/geo60.h` (`geo60_encode_128`, `geo60_distance_128`, `geo60_search_top1_128`, `geo60_search_batch_128`, `geo60_pairwise_matrix_128`, `geo60_bench_encode_ns`, plus hardware/version queries).

## 2. Conceptual Descriptor Structure (`128 B`)
The descriptor separates compact filtering metadata from multi-scale geometric payload across two `64 B` cache lines:
- **Line 0 — Header & Coarse Trunk (`64 B`):**
  - *Metadata Header:* Format tag, adaptive block-weighting coefficients, and coarse global shape scalars (rotational symmetry order, hole/topology bucket, elongation, solidity).
  - *Coarse Trunk:* Canonicalized angular contour harmonics (`60`-sector discretization), coarse radial/distance-field rings, and damped topological scalars.
- **Line 1 — Fine Extension & Tail (`64 B`):** Higher-order radial/curvature descriptors and multi-ring concavity / distance-field spread features.

Exact byte offsets, quantization constants, and canonicalization formulas are omitted because the encoder is distributed as an evaluation binary.

## 3. Continuity & Changes vs. `512B` ($\mathbb{Z}_{240}$ / Zenodo Snapshot)
- **Shared principles:** Pure-integer matching (`u8` L1 SAD via AVX2 `_mm256_sad_epu8` with scalar parity), `60`-sector angular resampling, and explicit separation of topological/hole features from boundary harmonics.
- **Replaced:** The `512 B` Zenodo snapshot used modular cyclic distance in $\mathbb{Z}_{240}$. The `128 B` architecture drops $\mathbb{Z}_{240}$ cyclic scoring in favor of rotation-canonicalized Base-60 complex DFT descriptors, radial/SDF rings, and block-weighted L1 SAD, cutting catalog RAM by `4×` (`24.4 MiB → 6.10 MiB`) and median single-core `256×256` encode latency from `1,410 µs` (`512 B`) to `588.1 µs` (prior `v0.1.1` measurement) / **`247.29 µs`** (`v0.2.0`, `taskset -c 0`, `120` masks, vs. `209.63 µs` on `v0.1.1` with the same script).

## 4. Solids vs. Holes & Conservative Early-Reject
- **Solids vs. holes:** Topological descriptors (hole bucket in the header and damped topology scalars in the coarse trunk) are evaluated alongside boundary harmonics, so shapes with internal holes remain separated even when outer contours are similar. External prefix masking (`[64..127] = 0`) confirms that hole-class Top-1 accuracy (`95.68%` under `RETR_CCOMP` split) is already preserved in Line 0.
- **Early-reject filter (`PruneMode`):** Before running the full `128 B` L1 SAD kernel, the matcher compares coarse header scalars (elongation, solidity, and in `Aggressive` mode, hole bucket) against fixed thresholds. Under `Conservative`, `30.04%` of `1,400`-shape pairs (`27.19%` at `N=50k` Standard) are rejected early with zero observed Top-1 loss (`97.29%`). Under `Aggressive`, `67.13%` (`-5.54 pp` Bullseye@40 vs. `Conservative` on `N=1,400`) and `76.33%` (`-2.14 pp` Bullseye@40 vs. `Conservative` at `N=50k`, reaching `3,724.8 QPS` median in live `.so` measurements) are pruned.

## 5. Known Limits & Audit Boundaries
- **In-cache branch overhead (`N = 1,400` L2 and `N = 50,000` L3):** Because `1,400 × 128 B = 175 KiB` fits in L2 and `50,000 × 128 B = 6.104 MiB` fits in L3, scalar early-reject branching in `Conservative` on **`v0.1.1`** was slower than unpruned AVX2 (`12.28` vs. `11.69 µs/q` at `1.4k`; `2,763.9` vs. `3,157.2 QPS` Standard and `3,415.5` vs. `4,473.9 QPS` Hole-Free at `50k`), while `Aggressive` improved `v0.1.1` median throughput on Standard (`3,724.8` vs. `3,157.2 QPS`) at the cost of worse `p95` (`351.02` vs. `333.09 µs/q`) and `-2.14 pp` Bullseye@40. On **`v0.2.0`** (branchless header-weight fusion, `50k real_mpeg7_planted`, `taskset -c 0`), unpruned `Off` reaches **`6,110.3 QPS` e2e** vs. **`4,529.7 QPS` e2e** (`Conservative`, `31.58%` pruned).
- **Source-audit boundary:** Without the encoder source, external auditors can verify C ABI behavior, AVX2/scalar parity, determinism, memory footprint, retrieval accuracy, and latency on arbitrary binary masks, **cannot** inspect internal quantization tables or recompile custom descriptor ablations.

## 6. Future Layout / Out-of-L3
The `128 B` distance metric is additively separable across the first and second `64 B` cache lines (`64 B + 64 B`). In [`../soa_dram_crossover.c`](../soa_dram_crossover.c) (`500,000` entries in DRAM, `taskset -c 0`), separating compact `8 B` headers from `128 B` payloads shows an empirical crossover at **`~25%` survivors** (`25.03%` = `1.01×`, `30.02%` = `0.91×`): an `SoA` header filter in DRAM must **prune `>= 75%`** of the bank to outperform sequential `Off` scanning.
