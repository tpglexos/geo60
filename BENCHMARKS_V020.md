# Geo60 v0.2.0 Benchmarks & Comparative Evidence (`v0.1.1` vs `v0.2.0`)

- **`v0.1.1` binary:** `bin/linux-x86_64/libgeo60.so` (`SHA-256 = 01c64946035dba49ef9f05b8bfe051e48ed83e001ebd686f3029d5e80fe2ed9a`).
- **`v0.2.0` binary:** `libgeo60.so` (`409 KiB`, `SHA-256 = c8a91f15e3aa1413edc1eddaf520174451f7e596bc1e78db68d11d9a00905c8a`, exposing the exact same 8 C-ABI symbols).
- **Key `v0.2.0` changes:**
  1. **Branchless header weight fusion** in the hot search loop, eliminating data-dependent branch mispredictions on real descriptor distributions.
  2. **Unaligned-safe AVX2 loads/stores (`loadu`)** across all C-ABI entry points (`encode_128`, `distance_128`, `search_top1_128`, `search_batch_128`, `pairwise_matrix_128`), eliminating `SIGSEGV` crashes on unaligned NumPy buffers (`addr % 64` in `{1, 8, 16, 32, 48}` tested with `0` diffs), while keeping `AlignedBank` (`64 B`) recommended for optimal cache-line throughput.
  3. **Descriptor compatibility notice:** `10` fine-curvature bytes (`[70..79]`) use a desaturated Q8 gain (`~1.05x`) to avoid `255` saturation on sharp corners; **banks serialized by `v0.1.1` must be re-encoded for `v0.2.0`**.
- **Host:** AMD Ryzen 7 5700X (8C/16T, L1d 256 KiB, L2 4 MiB, L3 32 MiB, AVX2), governor `schedutil`, pinned to `taskset -c 0`.
- **Note on `QPS`:** Reported as **`QPS end-to-end (from mean)`**, computed from total batch queries divided by wall seconds (including Python/`ctypes` call overhead).

## 1. Search Latency at N=50,000 (`taskset -c 0`, `seed=2026`)
| Workload | Mode | `v0.1.1` Mean (µs) | `v0.1.1` QPS (e2e) | `v0.2.0` Mean (µs) | `v0.2.0` Median (µs) | `v0.2.0` p95 (µs) | `v0.2.0` QPS (e2e) | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_only` | `off` | 187.35 | 5,266.5 | **160.98** | 160.09 | 166.18 | **6,122.2** | `1.16×` |
| `synthetic_only` | `conservative` | 279.71 | 3,540.6 | **266.77** | 270.38 | 289.50 | **3,713.8** | `1.05×` |
| `synthetic_only` | `moderate` | 281.49 | 3,515.4 | **266.60** | 273.66 | 288.18 | **3,717.4** | `1.06×` |
| `real_mpeg7_planted` | `off` | 398.34 | 2,490.6 | **161.38** | 159.74 | 166.93 | **6,110.3** | **`2.47×`** |
| `real_mpeg7_planted` | `conservative` | 383.46 | 2,590.0 | **218.37** | 220.07 | 258.40 | **4,529.7** | **`1.75×`** |
| `real_mpeg7_planted` | `moderate` | 362.65 | 2,735.9 | **231.12** | 240.11 | 277.19 | **4,281.7** | **`1.58×`** |

Reference flat AVX2 L1 loop in C (`-O3 -march=native`, no header/weights): `72.20 µs/query` (`13,850.5 QPS`).

## 2. Out-of-L3 `AoS` Scaling (`50k..1M`, `taskset -c 0`, `Off` mode)
| Bank Size | Memory | `v0.1.1` Median (µs) | `v0.1.1` QPS (e2e) | `v0.2.0` Mean (µs) | `v0.2.0` Median (µs) | `v0.2.0` QPS (e2e) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `50,000` | 6.10 MiB | 386.94 | 2,560.7 | **160.33** | **157.82** | **6,219.2** | `2.43×` |
| `250,000` | 30.52 MiB | 2,060.73 | 483.1 | **1,046.50** | **1,040.27** | **954.5** | `1.98×` |
| `500,000` | 61.04 MiB | 4,160.29 | 237.5 | **2,272.56** | **2,223.59** | **439.7** | `1.85×` |
| `1,000,000` | 122.07 MiB | 8,402.01 | 118.3 | **4,424.90** | **4,369.11** | **225.9** | `1.91×` |

**`SoA` DRAM Crossover (`N=500,000`, `taskset -c 0`):** Linear `Off` `1,835.29 µs/q` (`544.9 QPS`) vs. selective gather at `20%` (`1.41×`), **`25%` (`1.01×`, crossover)**, `30%` (`0.91×`), `40%` (`0.72×`). Thus an `SoA` header filter in DRAM must **prune `>= 75%` of the bank** (`<= 25%` survivors) to beat sequential `Off` scanning.

## 3. Perturbations, Non-Clipped Rotations & Sanity Checks (`v0.2.0`, N=140/subset)
- **MPEG-7 clean (`1,400` shapes):** `97.29%` LOO Top-1 (`Off` & `Conservative`), `80.43%` `Off` / `80.52%` `Conservative` Bullseye (vs. `Radial-128B` peak-aligned `88.93%` / `56.68%` and `FD-128B` outer-contour FFT `79.00%` / `50.65%`).
- **Kimia-99 external sanity check (`99` shapes, `9` classes):** `98.99%` LOO Top-1 (`Off`, `Conservative`, `Moderate`), `97.06%` `Off` / `97.15%` `Conservative` Bullseye (vs. `FD-128B` `80.81%` / `77.23%`).
- **Conservative heuristic pruning note:** `Conservative` uses header elongation/solidity bounds rather than an exact L1 lower bound, which can filter impostors out of Top-K (`97.15%` vs `97.06%` on `Kimia-99`).
- **Non-clipped rotations (`0/1400` border clipping):** `rot_17_scale_0.6` `95.71%`, `rot_53_scale_1.4` (`512×512`) **`95.71%`** (`SelfMed 98.0`), `rot_137_scale_1.0` (`512×512`) `95.00%` (vs `rot_53_scale_1.4_clipped_256` `91.43%`).
- **Border/occlusion/topology (`N=140`):** `dilate_1px`/`erode_1px` `93.57%`/`94.29%`, `occlude_5pct`/`10pct`/`20pct` `96.43%`/`92.14%`/`57.14%`, `punch_1_hole_3x3`/`punch_3_holes_5x5` `99.29%` (`0` `Conservative` false rejects), `fissure_2px_holed` `90.00%` (`0` false rejects).

## 4. `encode()` Cost (`v0.2.0`, `taskset -c 0`, 120 masks/size)
- `128×128`: mean `121.33 µs`, median `120.60 µs`, `p95 = 163.13 µs`.
- `256×256`: mean `242.43 µs`, median `247.29 µs`, `p95 = 335.20 µs`.
- `512×512`: mean `689.04 µs`, median `727.81 µs`, `p95 = 936.45 µs`.
