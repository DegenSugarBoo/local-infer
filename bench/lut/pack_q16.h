// Q16 packer: base-3 ternary, 5 trits per byte (3^5 = 243 <= 256).
// Layout (8-row groups, byte-major so one lane's 8-byte load covers 8 rows; N % 8 == 0, K % 128 == 0):
//   g = n / 8, r = n % 8, b = k / 128, nb = K / 128.
//   w[((g*nb + b)*26 + j)*8 + r] = byte j of row n, block b:
//       j in 0..24 : sum_{i<5} (t[128b+5j+i] + 1) * 3^i   (trit i = base-3 digit i, LSB first)
//       j == 25    : sum_{i<3} (t[128b+125+i] + 1) * 3^i  (digits 3,4 zero, masked in kernel)
//   sc[(g*nb + b)*8 + r] = fp16 scale of row n, block b.
// Per 128 weights: 26 trit bytes + 2 scale bytes = 28 bytes = 1.75 bits/weight.
// No padding; the per-(group, block) unit is 208 + 16 bytes, both multiples of 8.
#pragma once
#include "bench_common.h"
#include <stdlib.h>
#include <string.h>

static void pack_q16(const int8_t *t, const uint16_t *s, int N, int K,
                     void **w_out, size_t *w_bytes, void **s_out, size_t *s_bytes) {
    int nb = K / 128;
    size_t nw = (size_t)N * nb * 26, ns = (size_t)N * nb * 2;
    uint8_t *w = calloc(nw, 1);
    uint16_t *sc = malloc(ns);
    for (int n = 0; n < N; n++) {
        int g = n / 8, r = n % 8;
        for (int b = 0; b < nb; b++) {
            size_t gb = (size_t)g * nb + b;
            sc[gb * 8 + r] = s[(size_t)n * nb + b];
            const int8_t *tb = t + (size_t)n * K + (size_t)b * 128;
            for (int j = 0; j < 25; j++) {
                unsigned v = 0, p = 1;
                for (int i = 0; i < 5; i++) { v += (unsigned)(tb[5 * j + i] + 1) * p; p *= 3; }
                w[(gb * 26 + j) * 8 + r] = (uint8_t)v;
            }
            unsigned v = 0, p = 1;
            for (int i = 0; i < 3; i++) { v += (unsigned)(tb[125 + i] + 1) * p; p *= 3; }
            w[(gb * 26 + 25) * 8 + r] = (uint8_t)v;
        }
    }
    *w_out = w; *w_bytes = nw; *s_out = sc; *s_bytes = ns;
}

// Kernel variants. Fields: name, mpad (= M rows), threads per threadgroup, output columns per threadgroup.
// Names contain "mul_mv" so `--only mul_mv` runs them alongside the production mat-vec kernels.
static const LutVariant Q16_VARIANTS[] = {
    {"mul_mv_q16_mv1_f32",   1,  64, 16}, // M=1, 2 SG x 8 rows, x float
    {"mul_mv_q16_mv1x4_f32", 1, 128, 32}, // M=1, 4 SG x 8 rows, x float
    {"mul_mv_q16_t3_f16",    3,  64, 16}, // M=3, 2 SG x 8 rows, x half [3][K]
    {"mul_mv_q16_t3x4_f16",  3, 128, 32}, // M=3, 4 SG x 8 rows, x half [3][K]
};
static const int Q16_NVARIANTS = (int)(sizeof(Q16_VARIANTS) / sizeof(Q16_VARIANTS[0]));
