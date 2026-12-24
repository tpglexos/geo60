/*
 * soa_dram_crossover.c — Phase 5b microbenchmark: SoA in DRAM (500k = 61.04 MiB payload + 3.81 MiB 8B headers)
 * Sweeps controlled survivor rates (1%, 5%, 10%, 20%, 50%, 100%):
 *   compact 8B header filter -> gather 128B payload for survivors -> AVX2 L1 SAD
 * vs. linear AVX2 L1 SAD scan without filter (Off).
 */
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

static inline uint32_t l1_sad_128_avx2(const uint8_t *a, const uint8_t *b) {
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < 128; off += 32) {
        __m256i va = _mm256_load_si256((const __m256i *)(a + off));
        __m256i vb = _mm256_load_si256((const __m256i *)(b + off));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
    }
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, acc);
    return (uint32_t)(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    const size_t N = 500000;
    const size_t Q = 100;
    const int rates[] = {1, 5, 10, 20, 25, 30, 35, 40, 50, 100};
    const int n_rates = 10;

    uint64_t *headers = NULL;
    uint8_t *payloads = NULL;
    uint8_t *queries = NULL;
    if (posix_memalign((void **)&headers, 64, N * sizeof(uint64_t)) != 0) return 1;
    if (posix_memalign((void **)&payloads, 64, N * 128) != 0) return 1;
    if (posix_memalign((void **)&queries, 64, Q * 128) != 0) return 1;

    uint64_t rng = 2026ULL;
    for (size_t i = 0; i < N; i++) {
        // Store uniform [0, 99] bucket in low byte of 8B header for exact survivor-rate sweep
        headers[i] = (splitmix64(&rng) & ~0xFFULL) | (uint64_t)(splitmix64(&rng) % 100ULL);
    }
    for (size_t i = 0; i < N * 128; i++) payloads[i] = (uint8_t)(splitmix64(&rng) & 0xFF);
    for (size_t i = 0; i < Q * 128; i++) queries[i] = (uint8_t)(splitmix64(&rng) & 0xFF);

    volatile uint32_t sink = 0;

    // 1) Linear AVX2 baseline (Off — no header filter)
    for (size_t q = 0; q < 5; q++) {
        uint32_t best = 0xFFFFFFFFu;
        for (size_t i = 0; i < N; i++) {
            uint32_t d = l1_sad_128_avx2(queries + q * 128, payloads + i * 128);
            if (d < best) best = d;
        }
        sink ^= best;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t q = 0; q < Q; q++) {
        const uint8_t *qp = queries + q * 128;
        uint32_t best = 0xFFFFFFFFu;
        for (size_t i = 0; i < N; i++) {
            uint32_t d = l1_sad_128_avx2(qp, payloads + i * 128);
            if (d < best) best = d;
        }
        sink ^= best;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double off_us = (((t1.tv_sec - t0.tv_sec) * 1e6) + (t1.tv_nsec - t0.tv_nsec) * 1e-3) / (double)Q;
    printf("SOA_BASELINE_OFF n=%zu queries=%zu us_per_query=%.2f qps=%.1f\n",
           N, Q, off_us, 1e6 / off_us);

    // 2) SoA header filter + gather 128B payload for survivors
    for (int r = 0; r < n_rates; r++) {
        uint64_t thresh = (uint64_t)rates[r];
        clock_gettime(CLOCK_MONOTONIC, &t0);
        size_t survived_total = 0;
        for (size_t q = 0; q < Q; q++) {
            const uint8_t *qp = queries + q * 128;
            uint32_t best = 0xFFFFFFFFu;
            for (size_t i = 0; i < N; i++) {
                if ((headers[i] & 0xFFULL) < thresh) {
                    survived_total++;
                    uint32_t d = l1_sad_128_avx2(qp, payloads + i * 128);
                    if (d < best) best = d;
                }
            }
            sink ^= best;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us_q = (((t1.tv_sec - t0.tv_sec) * 1e6) + (t1.tv_nsec - t0.tv_nsec) * 1e-3) / (double)Q;
        double actual_pct = 100.0 * (double)survived_total / ((double)N * (double)Q);
        printf("SOA_SURVIVOR_PCT target=%d%% actual=%.2f%% us_per_query=%.2f qps=%.1f speedup_vs_off=%.2fx\n",
               rates[r], actual_pct, us_q, 1e6 / us_q, off_us / us_q);
    }

    fprintf(stderr, "sink=%u\n", sink);
    free(headers);
    free(payloads);
    free(queries);
    return 0;
}
