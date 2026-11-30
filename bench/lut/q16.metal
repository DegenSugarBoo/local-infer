#include <metal_stdlib>
using namespace metal;

// Q16: base-3 packed ternary (layout in pack_q16.h). One SIMD group owns one 8-row group.
// Lane l (0..25) owns byte l of each 26-byte block for all 8 rows: a single uint2 load.
// Lanes 26..31 are idle. Byte -> 5 trits via a 243-entry threadgroup LUT of packed int8 trits
// (one uint2 LDS read per byte). Each lane loads its 5 activations per block once and reuses them
// for all 8 rows and all M activation rows. Lane 25 owns only trits 125..127: x entries 3,4 are 0.

inline void q16_build_lut(threadgroup uint2 *E, uint tid, uint nthr) {
    for (uint i = tid; i < 243u; i += nthr) {
        uint v = i;
        uint8_t d[5];
        for (int j = 0; j < 5; j++) { d[j] = (uint8_t)(v % 3u); v /= 3u; }   // digit d = trit + 1
        uint8_t t[5];
        for (int j = 0; j < 5; j++) t[j] = (uint8_t)((int)d[j] - 1);           // two's complement int8
        E[i] = uint2((uint)t[0] | ((uint)t[1] << 8) | ((uint)t[2] << 16) | ((uint)t[3] << 24), (uint)t[4]);
    }
}

template <int M, typename XT>
inline void q16_body(device const uchar *w, device const half *sc, device const XT *x, device float *dst,
                     uint K, uint N, uint g, ushort tiisg, threadgroup const uint2 *E) {
    const uint nb = K / 128u;
    const bool active = tiisg < 26;
    const uint l = active ? (uint)tiisg : 0u;
    device const uint2 *wq = (device const uint2 *)w;      // [G][nb][26] x 8 rows
    device const half4 *s4 = (device const half4 *)sc;     // [G][nb][8] halves

    float acc[M][8];
    for (int m = 0; m < M; m++)
        for (int r = 0; r < 8; r++) acc[m][r] = 0.0f;

    #pragma unroll 4
    for (uint b = 0; b < nb; b++) {
        const uint gb = g * nb + b;
        float xv[M][5];
        for (int m = 0; m < M; m++) {
            for (int i = 0; i < 5; i++) {
                const bool ok = active && !(l == 25u && i >= 3);
                const uint k = ok ? (128u * b + 5u * l + (uint)i) : 0u;
                xv[m][i] = ok ? float(x[(uint)m * K + k]) : 0.0f;
            }
        }
        const uint2 q = active ? wq[gb * 26u + l] : uint2(0u);
        const half4 sA = s4[gb * 2u + 0u], sB = s4[gb * 2u + 1u];
        const float s[8] = {float(sA.x), float(sA.y), float(sA.z), float(sA.w),
                            float(sB.x), float(sB.y), float(sB.z), float(sB.w)};
        for (int r = 0; r < 8; r++) {
            const uint word = (r < 4) ? q.x : q.y;
            const uint byte = (word >> (8u * (uint)(r & 3))) & 0xFFu;
            const uint2 e = E[byte];
            const float4 ta = float4(as_type<char4>(e.x));
            const float tb = float(as_type<char4>(e.y).x);
            for (int m = 0; m < M; m++) {
                const float p = ta.x * xv[m][0] + ta.y * xv[m][1] + ta.z * xv[m][2] + ta.w * xv[m][3] + tb * xv[m][4];
                acc[m][r] += s[r] * p;
            }
        }
    }

    for (int m = 0; m < M; m++) {
        for (int r = 0; r < 8; r++) {
            const float t = simd_sum(acc[m][r]);
            const uint row = g * 8u + (uint)r;
            if (tiisg == 0 && row < N) dst[(uint)m * N + row] = t;
        }
    }
}

#define Q16_ENTRY(NAME, XT, M, NSG)                                                           \
kernel void NAME(                                                                             \
    device const uchar *w    [[buffer(0)]],                                                   \
    device const half  *sc   [[buffer(1)]],                                                   \
    device const XT    *x    [[buffer(2)]],                                                   \
    device       float *dst  [[buffer(3)]],                                                   \
    constant     uint2 &dims [[buffer(4)]],                                                   \
    uint3  tgpig [[threadgroup_position_in_grid]],                                            \
    ushort tiisg [[thread_index_in_simdgroup]],                                               \
    ushort sgitg [[simdgroup_index_in_threadgroup]],                                          \
    ushort tid   [[thread_index_in_threadgroup]]                                              \
) {                                                                                           \
    threadgroup uint2 E[243];                                                                 \
    q16_build_lut(E, tid, 32u * (uint)NSG);                                                   \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
    const uint g = tgpig.x * (uint)NSG + (uint)sgitg;                                         \
    if (g * 8u >= dims.y) return;                                                             \
    q16_body<M, XT>(w, sc, x, dst, dims.x, dims.y, g, tiisg, E);                              \
}

Q16_ENTRY(mul_mv_q16_mv1_f32,   float, 1, 2)
Q16_ENTRY(mul_mv_q16_mv1x4_f32, float, 1, 4)
Q16_ENTRY(mul_mv_q16_t3_f16,    half,  3, 2)
Q16_ENTRY(mul_mv_q16_t3x4_f16,  half,  3, 4)
#undef Q16_ENTRY
