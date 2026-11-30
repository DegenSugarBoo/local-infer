// Packer + variant table for the threadgroup-memory ternary LUT kernel (lut_tg.metal).
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "bench_common.h"

// weights: uint32 [K/16][N]; byte j of (kc,n) = sum_i (t[n][4g+i]+1)*3^i, g = 4*kc+j.
// scales : uint16 fp16 [K/128][N] (transposed from [N][K/128]).
static void pack_lut_tg(const int8_t *t, const uint16_t *s, int N, int K,
                        void **w_out, size_t *w_bytes, void **s_out, size_t *s_bytes) {
    size_t nw = (size_t)(K / 16) * N;
    uint32_t *w = (uint32_t *)calloc(nw, sizeof(uint32_t));
    for (int n = 0; n < N; n++) {
        const int8_t *row = t + (size_t)n * K;
        for (int g = 0; g < K / 4; g++) {
            const int8_t *p = row + 4 * g;
            uint32_t d = (uint32_t)(p[0] + 1) + 3u * (uint32_t)(p[1] + 1) + 9u * (uint32_t)(p[2] + 1) + 27u * (uint32_t)(p[3] + 1);
            w[(size_t)(g >> 2) * N + n] |= d << (8 * (g & 3));
        }
    }
    int nb = K / 128;
    uint16_t *sc = (uint16_t *)malloc((size_t)nb * N * sizeof(uint16_t));
    for (int n = 0; n < N; n++)
        for (int b = 0; b < nb; b++) sc[(size_t)b * N + n] = s[(size_t)n * nb + b];
    *w_out = w; *w_bytes = nw * sizeof(uint32_t);
    *s_out = sc; *s_bytes = (size_t)nb * N * sizeof(uint16_t);
}

static const LutVariant LUT_TG_VARIANTS[] = {
    {"lut_tg_mp4_g4_n1_l0", 4, 256, 256},
    {"lut_tg_mp4_g4_n2_l0", 4, 256, 512},
    {"lut_tg_mp4_g4_n4_l0", 4, 256, 1024},
    {"lut_tg_mp4_g8_n1_l0", 4, 256, 256},
    {"lut_tg_mp4_g8_n2_l0", 4, 256, 512},
    {"lut_tg_mp4_g8_n4_l0", 4, 256, 1024},
    {"lut_tg_mp8_g4_n1_l0", 8, 256, 256},
    {"lut_tg_mp8_g4_n1_l1", 8, 256, 256},
    {"lut_tg_mp8_g4_n2_l0", 8, 256, 512},
    {"lut_tg_mp8_g4_n2_l1", 8, 256, 512},
    {"lut_tg_mp8_g4_n4_l0", 8, 256, 1024},
    {"lut_tg_mp8_g4_n4_l1", 8, 256, 1024},
    {"lut_tg_mp8_g8_n1_l0", 8, 256, 256},
    {"lut_tg_mp8_g8_n1_l1", 8, 256, 256},
    {"lut_tg_mp8_g8_n2_l0", 8, 256, 512},
    {"lut_tg_mp8_g8_n2_l1", 8, 256, 512},
    {"lut_tg_mp8_g8_n4_l0", 8, 256, 1024},
    {"lut_tg_mp8_g8_n4_l1", 8, 256, 1024},
    {"lut_tg_mp16_g4_n1_l0", 16, 256, 256},
    {"lut_tg_mp16_g4_n1_l1", 16, 256, 256},
    {"lut_tg_mp16_g4_n2_l0", 16, 256, 512},
    {"lut_tg_mp16_g4_n2_l1", 16, 256, 512},
    {"lut_tg_mp16_g4_n4_l0", 16, 256, 1024},
    {"lut_tg_mp16_g4_n4_l1", 16, 256, 1024},
    {"lut_tg_mp16_g8_n1_l0", 16, 256, 256},
    {"lut_tg_mp16_g8_n1_l1", 16, 256, 256},
    {"lut_tg_mp16_g8_n2_l0", 16, 256, 512},
    {"lut_tg_mp16_g8_n2_l1", 16, 256, 512},
    {"lut_tg_mp16_g8_n4_l0", 16, 256, 1024},
    {"lut_tg_mp16_g8_n4_l1", 16, 256, 1024},
    {"lut_tg_mp32_g2_n1_l0", 32, 256, 256},
    {"lut_tg_mp32_g2_n1_l1", 32, 256, 256},
    {"lut_tg_mp32_g2_n2_l0", 32, 256, 512},
    {"lut_tg_mp32_g2_n2_l1", 32, 256, 512},
    {"lut_tg_mp32_g2_n4_l0", 32, 256, 1024},
    {"lut_tg_mp32_g2_n4_l1", 32, 256, 1024},
    {"lut_tg_mp32_g4_n1_l0", 32, 256, 256},
    {"lut_tg_mp32_g4_n1_l1", 32, 256, 256},
    {"lut_tg_mp32_g4_n2_l0", 32, 256, 512},
    {"lut_tg_mp32_g4_n2_l1", 32, 256, 512},
    {"lut_tg_mp32_g4_n4_l0", 32, 256, 1024},
    {"lut_tg_mp32_g4_n4_l1", 32, 256, 1024},
};
static const int LUT_TG_NVARIANTS = (int)(sizeof(LUT_TG_VARIANTS) / sizeof(LUT_TG_VARIANTS[0]));
