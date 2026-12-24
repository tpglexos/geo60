/*
 * geo60.h — Public C ABI for libgeo60 (v0.1.0, Binary Blackbox Distribution)
 * Copyright (c) 2026 Tomás Perez Gorojovsky — All Rights Reserved.
 * See LICENSE for permitted evaluation and blackbox auditing terms.
 */

#ifndef GEO60_H
#define GEO60_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Fixed descriptor size in bytes (2 x 64-byte L1 cache lines). */
#define GEO60_BYTECODE_LEN 128

/** Recommended alignment for optimal cache-line throughput (v0.2.0+ also tolerates unaligned buffers via vmovdqu). */
#define GEO60_BYTECODE_ALIGN 64

/** Sentinel distance returned when a pair is rejected by Slot-0 early pruning. */
#define GEO60_PRUNED_DISTANCE 1000000u

/** Early-pruning modes evaluated on the Slot-0 header before payload L1. */
typedef enum Geo60PruneMode {
    GEO60_PRUNE_OFF          = 0,
    GEO60_PRUNE_CONSERVATIVE = 1,
    GEO60_PRUNE_MODERATE     = 2,
    GEO60_PRUNE_AGGRESSIVE   = 3
} Geo60PruneMode;

/** 128-byte self-describing opaque descriptor aligned to a 64-byte cache line. */
#if defined(_MSC_VER)
__declspec(align(64))
#endif
typedef struct Geo60Bytecode {
    uint8_t bytes[GEO60_BYTECODE_LEN];
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
Geo60Bytecode;

/**
 * Encode a 2D binary silhouette mask (width * height bytes, foreground where > 0)
 * into a 128-byte Geo60Bytecode descriptor.
 * Returns 0 on success, -1 on invalid pointer or dimensions.
 */
int32_t geo60_encode_128(
    const uint8_t *mask_ptr,
    size_t width,
    size_t height,
    Geo60Bytecode *out
);

/**
 * Compute symmetric distance between descriptors `a` and `b` using the
 * header-based early-reject filter and weighted L1 SAD kernel under `prune_mode`.
 */
uint32_t geo60_distance_128(
    const Geo60Bytecode *a,
    const Geo60Bytecode *b,
    uint8_t prune_mode
);

/**
 * Search Top-1 nearest descriptor in a contiguous bank of `bank_len` entries.
 * Returns best index >= 0 (and writes best distance to `out_dist` if non-NULL),
 * or -1 on invalid arguments.
 */
int64_t geo60_search_top1_128(
    const Geo60Bytecode *query,
    const Geo60Bytecode *bank,
    size_t bank_len,
    uint8_t prune_mode,
    uint32_t *out_dist
);

/**
 * Batch Top-K search over a contiguous bank.
 * For each query in `queries[0..n_queries]`, writes `min(k, bank_len)` sorted
 * `(index, dist)` pairs into `out_indices` and `out_dists`.
 * Returns total early-pruned comparisons across the batch.
 */
uint64_t geo60_search_batch_128(
    const Geo60Bytecode *queries,
    size_t n_queries,
    const Geo60Bytecode *bank,
    size_t bank_len,
    size_t k,
    uint8_t prune_mode,
    uint32_t *out_indices,
    uint32_t *out_dists
);

/**
 * Compute full `n x n` symmetric pairwise distance matrix over `bank[0..n]`.
 * Writes `n * n` uint32 distances to `out_matrix` and returns pruned pair count.
 */
uint64_t geo60_pairwise_matrix_128(
    const Geo60Bytecode *bank,
    size_t n,
    uint8_t prune_mode,
    uint32_t *out_matrix
);

/**
 * Native microbenchmark: encode `mask_ptr` `reps` times and return average ns/call.
 */
uint64_t geo60_bench_encode_ns(
    const uint8_t *mask_ptr,
    size_t width,
    size_t height,
    uint32_t reps,
    Geo60Bytecode *out
);

/**
 * Native microbenchmark: run `reps` Top-1 scans over `bank[0..bank_len]` using the
 * first `n_queries` entries as queries, returning average ns/query.
 */
uint64_t geo60_bench_search_ns(
    const Geo60Bytecode *bank,
    size_t bank_len,
    size_t n_queries,
    uint8_t prune_mode,
    uint32_t reps
);

/** Returns 1 if AVX2 runtime dispatch is active on the host CPU, 0 otherwise. */
int32_t geo60_has_avx2(void);

#ifdef __cplusplus
}
#endif

#endif /* GEO60_H */
