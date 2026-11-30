// Packer for lut_shfl.metal (bitplane subset-sum tables held in registers, lookups via simd_shuffle).
// Layout:
//   weights: uint2 [K/32][N]  (index kc*N + n). .x = P plane (t==+1), .y = Q plane (t==-1);
//            bit i of a plane <-> k = 32*kc + i. 2 bits/weight, adjacent n adjacent in memory.
//   scales : uint16 (fp16) [K/128][N]  (index kb*N + n).
#pragma once
#include "bench_common.h"
#include <stdlib.h>
#include <string.h>

static void pack_lut_shfl(const int8_t *t, const uint16_t *s, int N, int K,
                          void **w_out, size_t *w_bytes, void **s_out, size_t *s_bytes) {
    int KC = K / 32, KB = K / 128;
    uint32_t *w = (uint32_t *)calloc((size_t)KC * N * 2, sizeof(uint32_t));
    uint16_t *sc = (uint16_t *)malloc((size_t)KB * N * sizeof(uint16_t));
    for (int n = 0; n < N; n++) {
        for (int kc = 0; kc < KC; kc++) {
            uint32_t p = 0, q = 0;
            for (int i = 0; i < 32; i++) {
                int8_t v = t[(size_t)n * K + kc * 32 + i];
                if (v > 0) p |= 1u << i; else if (v < 0) q |= 1u << i;
            }
            w[((size_t)kc * N + n) * 2 + 0] = p;
            w[((size_t)kc * N + n) * 2 + 1] = q;
        }
        for (int kb = 0; kb < KB; kb++) sc[(size_t)kb * N + n] = s[(size_t)n * KB + kb];
    }
    *w_out = w; *w_bytes = (size_t)KC * N * 8;
    *s_out = sc; *s_bytes = (size_t)KB * N * 2;
}

// name, mpad, tg_threads (=32*SG), n_per_tg (=32*SG*NPT)
static const LutVariant LUT_SHFL_VARIANTS[] = {
    {"shfl_mp4_n1_s4",  4, 128, 128},
    {"shfl_mp4_n2_s4",  4, 128, 256},
    {"shfl_mp4_n4_s4",  4, 128, 512},
    {"shfl_mp4_n8_s4",  4, 128, 1024},
    {"shfl_mp4_n4_s8",  4, 256, 1024},
    {"shfl_mp8_n2_s4",  8, 128, 256},
    {"shfl_mp8_n4_s4",  8, 128, 512},
    {"shfl_mp8_n4_s8",  8, 256, 1024},
    {"shfl_mp8_n8_s4",  8, 128, 1024},
    {"shfl_mp16_n1_s4", 16, 128, 128},
    {"shfl_mp16_n2_s4", 16, 128, 256},
    {"shfl_mp16_n4_s4", 16, 128, 512},
    {"shfl_mp16_n2_s8", 16, 256, 512},
    {"shfl_mp32_n1_s4", 32, 128, 128},
    {"shfl_mp32_n2_s4", 32, 128, 256},
    {"shfl_mp32_n1_s8", 32, 256, 256},
    {"shfl_mp32_n2_s8", 32, 256, 512},
};
static const int LUT_SHFL_NVARIANTS = (int)(sizeof(LUT_SHFL_VARIANTS) / sizeof(LUT_SHFL_VARIANTS[0]));
