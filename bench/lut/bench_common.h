// Shared contract between bench.m and the LUT kernel packers. Do not change without telling everyone.
#pragma once
#include <stdint.h>
#include <stddef.h>

// Problem: y[m][n] = sum_k s[n][k/128] * t[n][k] * x[m][k]
//   t: int8 ternary in {-1,0,1}, row-major [N][K]
//   s: fp16 bit patterns (uint16_t), row-major [N][K/128]
//   x: activations, already fp16-representable floats, row-major [M][K]
//   y: float [M][N] row-major (dst)
// LUT kernels receive x transposed as fp16: x_t[k][Mpad] (Mpad = M rounded up to 4, pad rows are 0).
// LUT kernel buffer slots: 0 = packed weights, 1 = packed scales, 2 = x_t (half), 3 = dst (float [M][N]),
//   4 = constant uint4 dims {K, N, M, Mpad}.

typedef struct {
    const char *name;   // Metal host name
    uint32_t mpad;      // the kernel handles exactly this Mpad (1..32 rows -> 4,8,16,32)
    uint32_t tg_threads;// threads per threadgroup (1D)
    uint32_t n_per_tg;  // output columns n per threadgroup; grid = N / n_per_tg (N divisible)
} LutVariant;

// A packer allocates (malloc) and fills the packed weight and scale buffers.
typedef void (*LutPackFn)(const int8_t *t, const uint16_t *s, int N, int K,
                          void **w_out, size_t *w_bytes, void **s_out, size_t *s_bytes);
