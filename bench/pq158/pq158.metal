// M=1 decode matvec microbench: production PQ2_vt8 (2.125 bpw) vs PQ1_58 (5 trits/byte, 1.625 bpw + scales).
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Baseline: copy of mul_mv_pq2_vt8_f32 from src/kernels_mvp.metal. Grid (N/16), TG (32,2).
// ---------------------------------------------------------------------------
kernel void mv_pq2_vt8(
    device const uint4  * w_qs     [[buffer(0)]],
    device const half4  * w_scales [[buffer(1)]],
    device const float2 * x_f2     [[buffer(2)]],
    device       float  * dst      [[buffer(3)]],
    constant     uint2  & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u;
    const uint sg_idx = tgpig.x * 2u + sgitg;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint4 * t_qs = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half4 * t_sc = w_scales + ((uint64_t)sg_idx * nb) * 2u;
    float4 sumf0 = float4(0.0f), sumf1 = float4(0.0f);
    const half2 bias = half2(1025.0h);
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float2 * xp = x_f2 + ib * 64u + it * 8u;
        const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        const uint4 w_a = t_qs[(ib * 8u + it) * 2u + 0u];
        const uint4 w_b = t_qs[(ib * 8u + it) * 2u + 1u];
        const float4 sc0 = float4(t_sc[ib * 2u + 0u]);
        const float4 sc1 = float4(t_sc[ib * 2u + 1u]);
        for (int r = 0; r < 4; r++) {
            uint w = w_a[r]; float2 a = float2(0.0f);
            a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
            a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
            a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
            a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
            a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
            a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
            a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
            a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
            sumf0[r] += (a.x + a.y) * sc0[r];
        }
        for (int r = 0; r < 4; r++) {
            uint w = w_b[r]; float2 a = float2(0.0f);
            a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
            a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
            a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
            a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
            a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
            a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
            a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
            a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
            sumf1[r] += (a.x + a.y) * sc1[r];
        }
    }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf0[r]); if (tiisg == 0 && first_row + (uint)r < N) dst[first_row + (uint)r] = t; }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf1[r]); if (tiisg == 0 && first_row + 4u + (uint)r < N) dst[first_row + 4u + (uint)r] = t; }
}

// ---------------------------------------------------------------------------
// PQ1_58 layout, per (8-row tile, 128-wide K block) = 208 bytes:
//   [it 0..7][row 0..7][3 bytes]  = 192 B : lane `it` owns K elements it*16 .. it*16+15.
//        bytes b0..b2 hold elements 0..14 (5 trits each, TQ1_0-style encoding, element 0 = most significant digit).
//   [row 0..7][2 bytes]           =  16 B : byte0 = trits of elements 15 of lanes 0..4, byte1 = lanes 5..7 (3 trits).
// Scales: same as baseline, [tile][ib][8 rows] half.
// Decode of one trit (digit 0..2): q = (enc * 3^n) & 255; d = (q * 3) >> 8; weight = d - 1.
// ---------------------------------------------------------------------------
static inline uint dig(uint enc, uint n) {   // n: power index (constant folded)
    uint p = n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u;
    return (((enc * p) & 255u) * 3u) >> 8;
}

kernel void mv_pq158_arith(
    device const uchar  * w_main   [[buffer(0)]],
    device const half4  * w_scales [[buffer(1)]],
    device const float4 * x_f4     [[buffer(2)]],
    device       float  * dst      [[buffer(3)]],
    constant     uint2  & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u;
    const uint sg_idx = tgpig.x * 2u + sgitg;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uchar * t_w = w_main + ((uint64_t)sg_idx * nb) * 208u;
    device const half4 * t_sc = w_scales + ((uint64_t)sg_idx * nb) * 2u;
    float4 sumf0 = float4(0.0f), sumf1 = float4(0.0f);
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float4 * xp = x_f4 + ib * 32u + it * 4u;
        float x[16];
        { float4 a = xp[0], b = xp[1], c = xp[2], d = xp[3];
          x[0]=a.x; x[1]=a.y; x[2]=a.z; x[3]=a.w; x[4]=b.x; x[5]=b.y; x[6]=b.z; x[7]=b.w;
          x[8]=c.x; x[9]=c.y; x[10]=c.z; x[11]=c.w; x[12]=d.x; x[13]=d.y; x[14]=d.z; x[15]=d.w; }
        float sx = 0.0f; for (int e = 0; e < 16; e++) sx += x[e];
        device const uchar * blk = t_w + (uint64_t)ib * 208u;
        // 24 bytes for this lane: 3 x uint2 (offset it*24, 8-byte aligned)
        device const uint2 * lp = (device const uint2 *)(blk + it * 24u);
        uint2 l0 = lp[0], l1 = lp[1], l2 = lp[2];
        uint lw[6] = { l0.x, l0.y, l1.x, l1.y, l2.x, l2.y };
        uint4 ex = *(device const uint4 *)(blk + 192u);
        uint exw[4] = { ex.x, ex.y, ex.z, ex.w };
        const float4 sc0 = float4(t_sc[ib * 2u + 0u]);
        const float4 sc1 = float4(t_sc[ib * 2u + 1u]);
        for (int r = 0; r < 8; r++) {
            // bytes 3r..3r+2 of the lane's 24
            uint bo = (uint)r * 3u;
            uint b0 = (lw[bo >> 2] >> ((bo & 3u) * 8u)) & 255u; uint bo1 = bo + 1u;
            uint b1 = (lw[bo1 >> 2] >> ((bo1 & 3u) * 8u)) & 255u; uint bo2 = bo + 2u;
            uint b2 = (lw[bo2 >> 2] >> ((bo2 & 3u) * 8u)) & 255u;
            float acc = 0.0f;
            acc += (float)dig(b0,0)*x[0] + (float)dig(b0,1)*x[1] + (float)dig(b0,2)*x[2] + (float)dig(b0,3)*x[3] + (float)dig(b0,4)*x[4];
            acc += (float)dig(b1,0)*x[5] + (float)dig(b1,1)*x[6] + (float)dig(b1,2)*x[7] + (float)dig(b1,3)*x[8] + (float)dig(b1,4)*x[9];
            acc += (float)dig(b2,0)*x[10] + (float)dig(b2,1)*x[11] + (float)dig(b2,2)*x[12] + (float)dig(b2,3)*x[13] + (float)dig(b2,4)*x[14];
            uint ew = exw[r >> 1] >> ((r & 1) * 16);
            uint e0 = ew & 255u, e1 = (ew >> 8) & 255u;
            uint d15 = it < 5u ? dig(e0, it) : dig(e1, it - 5u);
            acc += (float)d15 * x[15];
            float v = acc - sx;
            if (r < 4) sumf0[r] += v * sc0[r]; else sumf1[r - 4] += v * sc1[r - 4];
        }
    }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf0[r]); if (tiisg == 0 && first_row + (uint)r < N) dst[first_row + (uint)r] = t; }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf1[r]); if (tiisg == 0 && first_row + 4u + (uint)r < N) dst[first_row + 4u + (uint)r] = t; }
}

// Variant B: threadgroup-memory LUT, enc byte -> 5 half weights (d-1) packed as 3 x uint (half2,half2,half2).
kernel void mv_pq158_lut(
    device const uchar  * w_main   [[buffer(0)]],
    device const half4  * w_scales [[buffer(1)]],
    device const float4 * x_f4     [[buffer(2)]],
    device       float  * dst      [[buffer(3)]],
    constant     uint2  & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint lut[256 * 3];
    {
        const uint tid = (uint)sgitg * 32u + tiisg;
        for (uint e = tid; e < 256u; e += 64u) {
            half d0 = half((int)dig(e, 0) - 1), d1 = half((int)dig(e, 1) - 1), d2 = half((int)dig(e, 2) - 1), d3 = half((int)dig(e, 3) - 1), d4 = half((int)dig(e, 4) - 1);
            lut[e * 3u + 0u] = as_type<uint>(half2(d0, d1));
            lut[e * 3u + 1u] = as_type<uint>(half2(d2, d3));
            lut[e * 3u + 2u] = as_type<uint>(half2(d4, 0.0h));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint K = dims.x, N = dims.y, nb = K / 128u;
    const uint sg_idx = tgpig.x * 2u + sgitg;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uchar * t_w = w_main + ((uint64_t)sg_idx * nb) * 208u;
    device const half4 * t_sc = w_scales + ((uint64_t)sg_idx * nb) * 2u;
    float4 sumf0 = float4(0.0f), sumf1 = float4(0.0f);
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float4 * xp = x_f4 + ib * 32u + it * 4u;
        float4 xa = xp[0], xb = xp[1], xc = xp[2], xd = xp[3];
        float x[16] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w };
        device const uchar * blk = t_w + (uint64_t)ib * 208u;
        device const uint2 * lp = (device const uint2 *)(blk + it * 24u);
        uint2 l0 = lp[0], l1 = lp[1], l2 = lp[2];
        uint lw[6] = { l0.x, l0.y, l1.x, l1.y, l2.x, l2.y };
        uint4 ex = *(device const uint4 *)(blk + 192u);
        uint exw[4] = { ex.x, ex.y, ex.z, ex.w };
        const float4 sc0 = float4(t_sc[ib * 2u + 0u]);
        const float4 sc1 = float4(t_sc[ib * 2u + 1u]);
        for (int r = 0; r < 8; r++) {
            uint bo = (uint)r * 3u;
            uint bb[3];
            for (int j = 0; j < 3; j++) { uint o = bo + (uint)j; bb[j] = (lw[o >> 2] >> ((o & 3u) * 8u)) & 255u; }
            float2 a2 = float2(0.0f); float a1 = 0.0f;
            for (int j = 0; j < 3; j++) {
                uint L0 = lut[bb[j] * 3u], L1 = lut[bb[j] * 3u + 1u], L2 = lut[bb[j] * 3u + 2u];
                a2 = fma(float2(as_type<half2>(L0)), float2(x[5 * j + 0], x[5 * j + 1]), a2);
                a2 = fma(float2(as_type<half2>(L1)), float2(x[5 * j + 2], x[5 * j + 3]), a2);
                a1 = fma(float(as_type<half2>(L2).x), x[5 * j + 4], a1);
            }
            uint ew = exw[r >> 1] >> ((r & 1) * 16);
            uint d15 = it < 5u ? dig(ew & 255u, it) : dig((ew >> 8) & 255u, it - 5u);
            a1 = fma((float)((int)d15 - 1), x[15], a1);
            float v = a2.x + a2.y + a1;
            if (r < 4) sumf0[r] += v * sc0[r]; else sumf1[r - 4] += v * sc1[r - 4];
        }
    }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf0[r]); if (tiisg == 0 && first_row + (uint)r < N) dst[first_row + (uint)r] = t; }
    for (int r = 0; r < 4; r++) { float t = simd_sum(sumf1[r]); if (tiisg == 0 && first_row + 4u + (uint)r < N) dst[first_row + 4u + (uint)r] = t; }
}
