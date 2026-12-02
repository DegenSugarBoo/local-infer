#include <metal_stdlib>
using namespace metal;

struct block_q2_0 {
    half d;
    uint8_t qs[16];
};

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Fast 3-barrier float4 1024-point normalized FWHT for TG=(256, 1, 1) (4 floats/thread, zero reg spill!)
inline float4 fwht_1024_tg256_f4(
    float4 v,
    uint lid,
    ushort tiisg,
    ushort sgitg,
    threadgroup float4 * sh4
) {
    // Steps 0 & 1 (stride = 1, 2) inside float4
    float4 t = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t.x + t.z, t.y + t.w, t.x - t.z, t.y - t.w);

    // Steps 2..6 (stride = 4, 8, 16, 32, 64 -> simd lane bits 1..16)
    for (uint bit = 1u; bit < 32u; bit <<= 1u) {
        float4 p = simd_shuffle_xor(v, (ushort)bit);
        v = ((tiisg & (ushort)bit) != 0u) ? (p - v) : (v + p);
    }

    // Steps 7..9 (stride = 128, 256, 512 -> ping-pong sh4[512] prevents WAR race with only 3 barriers!)
    sh4[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float4 p = sh4[lid ^ 32u];
        v = ((sgitg & 1u) != 0u) ? (p - v) : (v + p);
        sh4[256u + lid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float4 p = sh4[256u + (lid ^ 64u)];
        v = ((sgitg & 2u) != 0u) ? (p - v) : (v + p);
        sh4[lid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float4 p = sh4[lid ^ 128u];
        v = ((sgitg & 4u) != 0u) ? (p - v) : (v + p);
    }
    return v * (1.0f / 32.0f);
}

// 4096-point normalized FWHT for TG=(1024,1,1), 4 floats/thread (Bonsai 2 9B: prism.hadamard.block_size 4096).
// Same butterfly network as the 1024 version (Sylvester order), extended by strides 1024 and 2048
// (thread bits 8, 9 = simdgroup bits 3, 4). Single 16 KB buffer, two barriers per cross-simdgroup stage.
inline float4 fwht_4096_tg1024_f4(
    float4 v,
    uint lid,
    ushort tiisg,
    ushort sgitg,
    threadgroup float4 * sh4
) {
    float4 t = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t.x + t.z, t.y + t.w, t.x - t.z, t.y - t.w);
    for (uint bit = 1u; bit < 32u; bit <<= 1u) {
        float4 p = simd_shuffle_xor(v, (ushort)bit);
        v = ((tiisg & (ushort)bit) != 0u) ? (p - v) : (v + p);
    }
    for (uint sb = 0u; sb < 5u; sb++) {
        sh4[lid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 p = sh4[lid ^ (32u << sb)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = (((uint)sgitg >> sb) & 1u) != 0u ? (p - v) : (v + p);
    }
    return v * (1.0f / 64.0f);
}

#if HAD_BLK == 4096
#define HAD_TRANSFORM(v) threadgroup float4 sh4[1024]; v = fwht_4096_tg1024_f4(v, lid, tiisg, sgitg, sh4)
#else
#define HAD_TRANSFORM(v) threadgroup float4 sh4[512]; v = fwht_1024_tg256_f4(v, lid, tiisg, sgitg, sh4)
#endif

// ---------------------------------------------------------------------------
// 1. Token Embedding Lookup (Q2_0) + Inverse Hadamard (FWHT_1024 then signs)
//    Grid: (K/1024, 1, 1), TG: (256, 1, 1) -> 1 byte -> 4 trits/thread, 4 KB shmem
// ---------------------------------------------------------------------------
kernel void embed_q2_0_inv_had(
    device const char  * src0   [[buffer(0)]],
    device const float * signs  [[buffer(1)]],
    device       float * dst    [[buffer(2)]],
    constant     uint2 & params [[buffer(3)]], // .x = K (5120), .y = token_id
    uint tg    [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = params.x;
    const uint tok = params.y;
    const uint nb = K / 64u;
    device const block_q2_0 * row = (device const block_q2_0 *)(src0 + (uint64_t)tok * nb * sizeof(block_q2_0));

    const uint base = tg * HAD_BLK + lid * 4u;
    const uint ib = base / 64u;
    const uint j = base & 63u;
    const float d = float(row[ib].d);
    const uint8_t byte = row[ib].qs[j >> 2u];
    float4 v = float4(
        float(int( byte       & 3u) - 1),
        float(int((byte >> 2) & 3u) - 1),
        float(int((byte >> 4) & 3u) - 1),
        float(int((byte >> 6) & 3u) - 1)
    ) * d;

    HAD_TRANSFORM(v);

    device const float4 * sp4 = (device const float4 *)(signs + base);
    device       float4 * dp4 = (device       float4 *)(dst + base);
    dp4[0] = v * sp4[0];
}

// ---------------------------------------------------------------------------
// 2. Vectorized float4 ResidualAdd + RMSNorm
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void rmsnorm_add_f32(
    device const float * inp   [[buffer(0)]],
    device const float * add_x [[buffer(1)]],
    device const float * w     [[buffer(2)]],
    device       float * res   [[buffer(3)]],
    device       float * out   [[buffer(4)]],
    constant     float & eps   [[buffer(5)]],
    constant     uint2 & args  [[buffer(6)]], // args.x = N (multiple of 4), args.y = do_add
    uint lid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint N4 = args.x >> 2u;
    const bool do_add = (args.y != 0u);
    device const float4 * inp4 = (device const float4 *)inp;
    device const float4 * add4 = (device const float4 *)add_x;
    device const float4 * w4   = (device const float4 *)w;
    device       float4 * res4 = (device       float4 *)res;
    device       float4 * out4 = (device       float4 *)out;

    float ss = 0.0f;
    for (uint i = lid; i < N4; i += 256u) {
        float4 v = inp4[i];
        if (do_add) {
            v += add4[i];
            res4[i] = v;
        }
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = (sh[0] + sh[1] + sh[2] + sh[3]) + (sh[4] + sh[5] + sh[6] + sh[7]);
        sh[0] = rsqrt(tot / float(args.x) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    device const float4 * src4 = do_add ? (device const float4 *)res : inp4;
    for (uint i = lid; i < N4; i += 256u) {
        out4[i] = src4[i] * inv * w4[i];
    }
}

// ---------------------------------------------------------------------------
// 3. Forward Hadamard (TG=256 float4 3-barrier FWHT_1024!)
//    Grid: (N/1024, 1, 1), TG: (256, 1, 1) -> high occupancy across cores!
// ---------------------------------------------------------------------------
kernel void hadamard_fwd_f32(
    device const float * inp   [[buffer(0)]],
    device const float * aux   [[buffer(1)]],
    device const float * signs [[buffer(2)]],
    device       float * out   [[buffer(3)]],
    constant     uint  & mode  [[buffer(4)]], // 0=plain, 1=swiglu, 2=gdn_v_perm
    uint tg    [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint base = tg * HAD_BLK + lid * 4u;
    float4 v;

    if (mode == 1u) {
        float4 g = *(device const float4 *)(inp + base);
        float4 u = *(device const float4 *)(aux + base);
        float4 s = *(device const float4 *)(signs + base);
        v = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w)) * u * s;
    } else if (mode == 2u) {
        uint hp = base >> 7u;
        uint d0 = base & 127u;
        uint gk = hp / VH_PER_KH;
        uint r_rep = hp - gk * VH_PER_KH;
        uint src_base = ((r_rep * N_KH + gk) << 7u) | d0;
        v = *(device const float4 *)(inp + src_base) * *(device const float4 *)(signs + base);
    } else if (mode == 3u) {
        v = *(device const float4 *)(inp + base);
    } else {
        v = *(device const float4 *)(inp + base) * *(device const float4 *)(signs + base);
    }

    HAD_TRANSFORM(v);
    *(device float4 *)(out + base) = v;
}

// ---------------------------------------------------------------------------
// 4. Q2_0 MatVec (exact MVP kernel, row-major block_q2_0)
//    Grid: (ceil(N / (4 * 2)), 1, 1), TG: (32, 2, 1)
// ---------------------------------------------------------------------------
kernel void mul_mv_q2_0_f32(
    device const char  * src0 [[buffer(0)]],
    device const float * src1 [[buffer(1)]],
    device       float * dst  [[buffer(2)]],
    constant     uint2 & dims [[buffer(3)]], // dims.x = K, dims.y = N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 64u;
    const uint first_row = (tgpig.x * 2u + sgitg) * 4u;
    if (first_row >= N) return;
    const uint row_stride = nb * sizeof(block_q2_0);

    device const block_q2_0 * ax[4];
    for (int r = 0; r < 4; r++) {
        uint row = min(first_row + (uint)r, N - 1u);
        ax[r] = (device const block_q2_0 *)(src0 + (uint64_t)row * row_stride);
    }

    const ushort ix = tiisg >> 2;
    const ushort it = tiisg & 3u;
    const ushort il = it * 16u;

    float yl[16];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float * yb = src1 + ix * 64u + il;

    for (uint ib = ix; ib < nb; ib += 8u) {
        float sumy = 0.0f;
        for (short j = 0; j < 4; j++) {
            const float y0 = yb[4 * j + 0];
            const float y1 = yb[4 * j + 1];
            const float y2 = yb[4 * j + 2];
            const float y3 = yb[4 * j + 3];
            sumy += (y0 + y1) + (y2 + y3);
            yl[4 * j + 0] = y3 - 4.0f * y2;
            yl[4 * j + 1] = y2 - 4.0f * y1;
            yl[4 * j + 2] = y1 - 4.0f * y0;
            yl[4 * j + 3] = y0;
        }
        for (int r = 0; r < 4; r++) {
            device const block_q2_0 * qb = ax[r] + ib;
            device const uint8_t * qs = qb->qs + it * 4;
            float acc = 0.0f;
            for (short j = 0; j < 4; j++) {
                const float b = (float)qs[j];
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * yl[4 * j + 0];
                acc += floor(16.0f * u) * yl[4 * j + 1];
                acc += floor(64.0f * u) * yl[4 * j + 2];
                acc +=               b  * yl[4 * j + 3];
            }
            sumf[r] += (float)qb->d * (acc - sumy);
        }
        yb += 64u * 8u;
    }

    for (int r = 0; r < 4; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. PQ2_0-vtile8 Coalesced MatVec (2.125 bpw, uint4x2, zero TG barriers, exact FP32!)
//     Grid: (N / 16, 1, 1), TG: (32, 2, 1)
// ---------------------------------------------------------------------------
kernel void mul_mv_pq2_vt8_f32(
    device const uint4  * w_qs     [[buffer(0)]],
    device const half4  * w_scales [[buffer(1)]],
    device const float2 * x_f2     [[buffer(2)]],
    device       float  * dst      [[buffer(3)]],
    constant     uint2  & dims     [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint sg_idx = tgpig.x * 2u + sgitg;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3; // 0..3
    const ushort it = tiisg & 7u; // 0..7

    device const uint4 * t_qs = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half4 * t_sc = w_scales + ((uint64_t)sg_idx * nb) * 2u;

    float4 sumf0 = float4(0.0f);
    float4 sumf1 = float4(0.0f);
    const half2 bias = half2(1025.0h);

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float2 * xp = x_f2 + ib * 64u + it * 8u;
        const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float2 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        const uint4 w_a = t_qs[(ib * 8u + it) * 2u + 0u];
        const uint4 w_b = t_qs[(ib * 8u + it) * 2u + 1u];
        const float4 sc0 = float4(t_sc[ib * 2u + 0u]);
        const float4 sc1 = float4(t_sc[ib * 2u + 1u]);

        for (int r = 0; r < 4; r++) {
            uint w = w_a[r];
            float2 a = float2(0.0f);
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
            uint w = w_b[r];
            float2 a = float2(0.0f);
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

    for (int r = 0; r < 4; r++) {
        float t = simd_sum(sumf0[r]);
        if (tiisg == 0 && first_row + (uint)r < N) dst[first_row + (uint)r] = t;
    }
    for (int r = 0; r < 4; r++) {
        float t = simd_sum(sumf1[r]);
        if (tiisg == 0 && first_row + 4u + (uint)r < N) dst[first_row + 4u + (uint)r] = t;
    }
}

// ---------------------------------------------------------------------------
// 4c. Fused PQ2_0-vt8 Gate + Up + SiLU * Up * Signs (FFN Iter 4b)
//     Reads x_had ONCE for both gate & up projections, outputs buf_a * signs ready for pure FWHT!
//     Grid: (N / 16, 1, 1), TG: (32, 2, 1)
// ---------------------------------------------------------------------------
kernel void mul_mv_pq2_vt8_pair_swiglu_f32(
    device const uint4  * g_qs     [[buffer(0)]],
    device const half4  * g_scales [[buffer(1)]],
    device const uint4  * u_qs     [[buffer(2)]],
    device const half4  * u_scales [[buffer(3)]],
    device const float2 * x_f2     [[buffer(4)]],
    device const float  * signs    [[buffer(5)]],
    device       float  * dst      [[buffer(6)]],
    constant     uint2  & dims     [[buffer(7)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint sg_idx = tgpig.x * 2u + sgitg;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3; // 0..3
    const ushort it = tiisg & 7u; // 0..7
    const uint64_t qs_base = ((uint64_t)sg_idx * nb) * 16u;
    const uint64_t sc_base = ((uint64_t)sg_idx * nb) * 2u;

    device const uint4 * g_q = g_qs + qs_base;
    device const half4 * g_s = g_scales + sc_base;
    device const uint4 * u_q = u_qs + qs_base;
    device const half4 * u_s = u_scales + sc_base;

    float4 sg0 = float4(0.0f), sg1 = float4(0.0f);
    float4 su0 = float4(0.0f), su1 = float4(0.0f);
    const half2 bias = half2(1025.0h);

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float2 * xp = x_f2 + ib * 64u + it * 8u;
        const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float2 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        const uint64_t qoff = (uint64_t)(ib * 8u + it) * 2u;
        const uint64_t soff = (uint64_t)ib * 2u;

        // Gate 8 rows
        {
            const uint4 wa = g_q[qoff + 0u];
            const uint4 wb = g_q[qoff + 1u];
            const float4 sc0 = float4(g_s[soff + 0u]);
            const float4 sc1 = float4(g_s[soff + 1u]);
            for (int r = 0; r < 4; r++) {
                uint w = wa[r];
                float2 a = float2(0.0f);
                a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
                a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
                a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
                a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
                a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
                a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
                a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
                a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
                sg0[r] += (a.x + a.y) * sc0[r];
            }
            for (int r = 0; r < 4; r++) {
                uint w = wb[r];
                float2 a = float2(0.0f);
                a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
                a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
                a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
                a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
                a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
                a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
                a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
                a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
                sg1[r] += (a.x + a.y) * sc1[r];
            }
        }

        // Up 8 rows (reusing x0..x7 from registers!)
        {
            const uint4 wa = u_q[qoff + 0u];
            const uint4 wb = u_q[qoff + 1u];
            const float4 sc0 = float4(u_s[soff + 0u]);
            const float4 sc1 = float4(u_s[soff + 1u]);
            for (int r = 0; r < 4; r++) {
                uint w = wa[r];
                float2 a = float2(0.0f);
                a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
                a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
                a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
                a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
                a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
                a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
                a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
                a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
                su0[r] += (a.x + a.y) * sc0[r];
            }
            for (int r = 0; r < 4; r++) {
                uint w = wb[r];
                float2 a = float2(0.0f);
                a = fma(float2(as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias), x0, a);
                a = fma(float2(as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias), x1, a);
                a = fma(float2(as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias), x2, a);
                a = fma(float2(as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias), x3, a);
                a = fma(float2(as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias), x4, a);
                a = fma(float2(as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias), x5, a);
                a = fma(float2(as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias), x6, a);
                a = fma(float2(as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias), x7, a);
                su1[r] += (a.x + a.y) * sc1[r];
            }
        }
    }

    for (int r = 0; r < 4; r++) {
        float tg = simd_sum(sg0[r]);
        float tu = simd_sum(su0[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            uint row = first_row + (uint)r;
            dst[row] = silu_f32(tg) * tu * signs[row];
        }
    }
    for (int r = 0; r < 4; r++) {
        float tg = simd_sum(sg1[r]);
        float tu = simd_sum(su1[r]);
        if (tiisg == 0 && first_row + 4u + (uint)r < N) {
            uint row = first_row + 4u + (uint)r;
            dst[row] = silu_f32(tg) * tu * signs[row];
        }
    }
}

// Helper to initialize KV cache pages for --bd depth benchmarking
kernel void init_kv_bench(
    device half * k_cache [[buffer(0)]],
    device half * v_cache [[buffer(1)]],
    constant uint & n_halfs [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_halfs) return;
    k_cache[gid] = (half)0.01f;
    v_cache[gid] = (half)0.01f;
}

// ---------------------------------------------------------------------------
// 5. F32 MatVec (for small ssm_alpha / ssm_beta [5120, 48])
//    Plus vectorized float4 pair kernel reading x_norm once!
// ---------------------------------------------------------------------------
kernel void mul_mv_f32_pair(
    device const float4 * w_a   [[buffer(0)]],
    device const float4 * w_b   [[buffer(1)]],
    device const float4 * x4    [[buffer(2)]],
    device       float  * dst_a [[buffer(3)]],
    device       float  * dst_b [[buffer(4)]],
    constant     uint2  & dims  [[buffer(5)]], // .x = K/4, .y = N
    uint row   [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K4 = dims.x;
    if (row >= dims.y) return;
    device const float4 * wa = w_a + (uint64_t)row * K4;
    device const float4 * wb = w_b + (uint64_t)row * K4;
    float2 acc = float2(0.0f);
    for (uint i = lid; i < K4; i += 128u) {
        float4 xv = x4[i];
        acc.x += dot(wa[i], xv);
        acc.y += dot(wb[i], xv);
    }
    acc.x = simd_sum(acc.x);
    acc.y = simd_sum(acc.y);
    threadgroup float2 sh[4];
    if (tiisg == 0) sh[sgitg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float2 tot = sh[0] + sh[1] + sh[2] + sh[3];
        dst_a[row] = tot.x;
        dst_b[row] = tot.y;
    }
}

kernel void mul_mv_f32_f32(
    device const float * src0 [[buffer(0)]],
    device const float * src1 [[buffer(1)]],
    device       float * dst  [[buffer(2)]],
    constant     uint2 & dims [[buffer(3)]], // K, N
    uint row   [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    if (row >= dims.y) return;
    device const float * w = src0 + (uint64_t)row * K;
    float s = 0.0f;
    for (uint i = lid; i < K; i += 256u) {
        s += w[i] * src1[i];
    }
    s = simd_sum(s);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = 0.0f;
        for (uint j = 0; j < 8; j++) tot += sh[j];
        dst[row] = tot;
    }
}

// ---------------------------------------------------------------------------
// 6. GDN Pre-Recurrence: Conv1D(4) + State Shift + SiLU + Q/K L2 Norm
//    conv_state: float[conv_dim * 3] arranged as float3 or float[conv_dim][3] -> let's use float4[conv_dim] (xyz = 3 history)!
//    Wait: using float4 per channel is 16B aligned!
//    Kernel A: conv1d + silu + shift state (Grid: (ceil(conv_dim/256), 1, 1), TG: (256, 1, 1))
//    Kernel B: L2 norm per head on Q[16][128] and K[16][128] (Grid: (32, 1, 1), TG: (128, 1, 1))
// ---------------------------------------------------------------------------
kernel void gdn_conv_silu(
    device const float  * qkv_in     [[buffer(0)]], // [10240]
    device const float4 * conv_w     [[buffer(1)]], // [10240] x float4
    device       float4 * conv_state [[buffer(2)]], // .xyz = [t-3, t-2, t-1]
    device       float  * conv_out   [[buffer(3)]], // [10240]
    constant     uint   & conv_dim   [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= conv_dim) return;
    float4 s = conv_state[gid];
    float x = qkv_in[gid];
    float4 inp = float4(s.x, s.y, s.z, x);
    float acc = dot(inp, conv_w[gid]);
    conv_out[gid] = silu_f32(acc);
    conv_state[gid] = float4(s.y, s.z, x, 0.0f);
}

kernel void gdn_qk_l2norm(
    device       float * qkv_conv [[buffer(0)]], // first 32 heads of 128 floats (16 Q + 16 K)
    constant     float & eps      [[buffer(1)]],
    uint head  [[threadgroup_position_in_grid]], // 0..31
    uint lid   [[thread_index_in_threadgroup]],  // 0..127
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    device float * p = qkv_conv + head * 128u;
    float v = p[lid];
    float ss = simd_sum(v * v);
    threadgroup float sh[4];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        sh[0] = rsqrt(sh[0] + sh[1] + sh[2] + sh[3] + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p[lid] = v * sh[0];
}

// ---------------------------------------------------------------------------
// 7. GDN Linear Attention Recurrence + NormGated
//    State layout: state[48][128][128] (h, row i20, col is), row-major [128] contiguous!
//    Grid: (1, 48, 1), TG: (32, 4, 1)? No: for exact simplicity and speed:
//      48 heads = 48 threadgroups in Y, 16 row-groups or 128 rows split cleanly:
//      Grid: (8, 48, 1), TG: (32, 4, 1) -> wait: 8 * 16 rows = 128 rows? No:
//      Each row i20 (0..127) can be owned by 1 simdgroup of 32 threads (each thread holds 4 elements ls[0..3] = is + 0,32,64,96!),
//      OR 8 lanes per row! Wait: 32 threads per row -> NO, 16 rows per TG -> Grid: (32, 48, 1), TG: (32, 4, 1) -> 4 rows per TG, 1 simdgroup per row!
//      Let's check: 48 * 32 = 1536 TGs, each SG processes 1 row i20 (is = tiisg, +32, +64, +96)! ZERO loop overhead, exact simd_sum!
// ---------------------------------------------------------------------------
kernel void gdn_recurrence_norm_gated(
    device const float * qkv_conv [[buffer(0)]], // q[16*128], k[16*128], v[48*128]
    device const float * alpha    [[buffer(1)]], // [48]
    device const float * beta     [[buffer(2)]], // [48]
    device const float * ssm_a    [[buffer(3)]], // [48]
    device const float * dt_bias  [[buffer(4)]], // [48]
    device const float * z_gate   [[buffer(5)]], // [48*128]
    device const float * ssm_norm [[buffer(6)]], // [128]
    device       half  * state    [[buffer(7)]], // [48 * 128 * 128]
    device       float * dst      [[buffer(8)]], // [48 * 128]
    constant     float & eps      [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]], // x: 0..31 (4 rows each -> 128 rows), y: 0..47 (head)
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint h   = tgpig.y;      // 0..47
    const uint hk  = h % N_KH;      // h % 16
    const uint i20 = tgpig.x * 4u + sgitg; // 0..127
    if (i20 >= 128u) return;

    device const float * q_ptr = qkv_conv + hk * 128u;
    device const float * k_ptr = qkv_conv + GDN_KOFF + hk * 128u;
    device const float * v_ptr = qkv_conv + GDN_VOFF + h * 128u;
    device half  * s_ptr = state + (h * 128u + i20) * 128u;

    const float x_a = alpha[h] + dt_bias[h];
    const float sp  = (x_a > 20.0f) ? x_a : log(1.0f + exp(x_a));
    const float g_exp = exp(ssm_a[h] * sp);
    const float b_sig = 1.0f / (1.0f + exp(-beta[h]));
    const float scale = 1.0f / sqrt(128.0f);

    float s0 = float(s_ptr[tiisg +  0u]) * g_exp;
    float s1 = float(s_ptr[tiisg + 32u]) * g_exp;
    float s2 = float(s_ptr[tiisg + 64u]) * g_exp;
    float s3 = float(s_ptr[tiisg + 96u]) * g_exp;

    const float k0 = k_ptr[tiisg +  0u];
    const float k1 = k_ptr[tiisg + 32u];
    const float k2 = k_ptr[tiisg + 64u];
    const float k3 = k_ptr[tiisg + 96u];

    float sk = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
    float d  = (v_ptr[i20] - sk) * b_sig;

    s0 += k0 * d;
    s1 += k1 * d;
    s2 += k2 * d;
    s3 += k3 * d;

    s_ptr[tiisg +  0u] = (half)s0;
    s_ptr[tiisg + 32u] = (half)s1;
    s_ptr[tiisg + 64u] = (half)s2;
    s_ptr[tiisg + 96u] = (half)s3;

    float y = simd_sum(
        s0 * q_ptr[tiisg +  0u] +
        s1 * q_ptr[tiisg + 32u] +
        s2 * q_ptr[tiisg + 64u] +
        s3 * q_ptr[tiisg + 96u]
    ) * scale;

    // Wait: we need RMSNorm across the 128 values of head `h`, which span 32 TGs!
    // So store raw `y` into `dst[h*128 + i20]` and run tiny fast 48-TG norm_gated kernel right after!
    if (tiisg == 0) {
        dst[h * 128u + i20] = y;
    }
}

kernel void gdn_norm_gated(
    device const float * gdn_y    [[buffer(0)]], // [48 * 128]
    device const float * z_gate   [[buffer(1)]], // [48 * 128]
    device const float * ssm_norm [[buffer(2)]], // [128]
    device const float * signs    [[buffer(3)]], // [6144] (already permuted order)
    device       float * dst      [[buffer(4)]], // [48 * 128] permuted & signed
    constant     float & eps      [[buffer(5)]],
    uint head  [[threadgroup_position_in_grid]], // 0..47
    uint lid   [[thread_index_in_threadgroup]],  // 0..127
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint idx = head * 128u + lid;
    float v = gdn_y[idx];
    float ss = simd_sum(v * v);
    threadgroup float sh[4];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        sh[0] = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gk = head % N_KH;
    const uint r_rep = head / N_KH;
    const uint hp = gk * VH_PER_KH + r_rep;
    const uint dst_idx = hp * 128u + lid;
    float normed = v * sh[0] * ssm_norm[lid];
    dst[dst_idx] = (normed * silu_f32(z_gate[idx])) * signs[dst_idx];
}

// ---------------------------------------------------------------------------
// 8. Full Attention: Q/K RMSNorm + NEOX Partial M-RoPE (dim=64/256) + KV Write
//    q_full: [24 heads][512] -> Q is first 256, gate is second 256
//    k_in:   [4 heads][256]
//    v_in:   [4 heads][256]
//    Writes: q_ready[24][256], gate_out[24][256], k_cache[pos][4][256] (half), v_cache[pos][4][256] (half)
//    Grid: (24 + 4 = 28, 1, 1), TG: (256, 1, 1) -> h=0..23 processes Q[h], h=24..27 processes KV[h-24]
// ---------------------------------------------------------------------------
kernel void attn_prep_norm_rope_kv(
    device const float * q_full    [[buffer(0)]], // [24 * 512]
    device const float * k_in      [[buffer(1)]], // [4 * 256]
    device const float * v_in      [[buffer(2)]], // [4 * 256]
    device const float * q_norm_w  [[buffer(3)]], // [256]
    device const float * k_norm_w  [[buffer(4)]], // [256]
    device       float * q_out     [[buffer(5)]], // [24 * 256]
    device       float * gate_out  [[buffer(6)]], // [24 * 256]
    device       half  * k_cache   [[buffer(7)]], // [max_ctx * 4 * 256]
    device       half  * v_cache   [[buffer(8)]], // [max_ctx * 4 * 256]
    constant     uint2 & pos_rope  [[buffer(9)]], // .x = pos, .y = rope_dim (64)
    constant     float2& params    [[buffer(10)]],// .x = eps, .y = freq_base (1e7)
    uint h     [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]], // 0..255
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint pos = pos_rope.x;
    const uint rope_dim = pos_rope.y;
    const float eps = params.x;
    const float freq_base = params.y;

    const bool is_q = (h < N_HEAD);
    const uint hk = h - N_HEAD;
    float x;
    float nw;
    if (is_q) {
        x  = q_full[h * 512u + lid];
        gate_out[h * 256u + lid] = q_full[h * 512u + 256u + lid];
        nw = q_norm_w[lid];
    } else {
        x  = k_in[hk * 256u + lid];
        nw = k_norm_w[lid];
        v_cache[((uint64_t)pos * N_HEAD_KV + hk) * 256u + lid] = (half)v_in[hk * 256u + lid];
    }

    float ss = simd_sum(x * x);
    threadgroup float sh[256]; // store normalized vector for NEOX pair read cleanly!
    threadgroup float sg_sum[8];
    if (tiisg == 0) sg_sum[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; s++) tot += sg_sum[s];
        sg_sum[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[lid] = x * sg_sum[0] * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh[lid];
    if (lid < rope_dim) {
        uint half_r = rope_dim >> 1u; // 32
        uint ic = (lid < half_r) ? lid : (lid - half_r);
        float iw = float(ic * 2u);
        float theta = float(pos) * pow(freq_base, -iw / float(rope_dim));
        float c = cos(theta);
        float s = sin(theta);
        float x0 = sh[ic];
        float x1 = sh[ic + half_r];
        out_v = (lid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[h * 256u + lid] = out_v;
    } else {
        k_cache[((uint64_t)pos * N_HEAD_KV + hk) * 256u + lid] = (half)out_v;
    }
}

// ---------------------------------------------------------------------------
// 9. Full Attention Decode + Gating (GQA 24 query heads -> 4 KV heads)
//    Grid: (24, 1, 1), TG: (256, 1, 1)
//    1 thread per head_dim element (lid = 0..255), 8 simdgroups collaborate on KV positions or
//    EVEN CLEANER for guaranteed numerical parity:
//      8 simdgroups scan strides of t = sgitg, sgitg+8, ...? Wait:
//      If lid = 0..255 (8 simdgroups of 32 threads): each simdgroup handles 1 chunk of 32 dims? NO!
//      Let 256 threads in TG compute ONE `pos` at a time via tg reduction? Wait: if seq=8192, 8192 barriers is too slow!
//      Instead: split `t` across `32` workers or use 1 simdgroup = 1 KV slice!
//      EVEN CLEANER & FAST FOR MVP:
//        8 simdgroups in TG (32 lanes each): each simdgroup holds 8 dims of q_h (256/32 = 8 floats per lane!),
//        so `sgitg` streams `t = sgitg, sgitg + 8, ...` INDEPENDENTLY with ZERO threadgroup barriers inside the t-loop!!
//        Each simdgroup tracks its OWN online softmax `(m_sg, l_sg, out_sg[8])`, and at the end merges across the 8 simdgroups in shared mem (8 entries)!
//        Wait: 8x faster AND clean FP32 accuracy! Let's check: head_dim=256 / 32 lanes = 8 floats per lane (`half4` loads from k_cache/v_cache!).
// ---------------------------------------------------------------------------
kernel void attn_gqa_decode_gated(
    device const float * q_in      [[buffer(0)]], // [24 * 256]
    device const float * gate_in   [[buffer(1)]], // [24 * 256]
    device const half  * k_cache   [[buffer(2)]], // [seq * 4 * 256]
    device const half  * v_cache   [[buffer(3)]], // [seq * 4 * 256]
    device       float * dst       [[buffer(4)]], // [24 * 256]
    constant     uint  & seq_len   [[buffer(5)]], // pos + 1
    uint h     [[threadgroup_position_in_grid]],  // 0..23
    uint lid   [[thread_index_in_threadgroup]],   // 0..255
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint hkv = h / GQA; // 24 / 4 = 6
    const float kq_scale = 1.0f / 16.0f; // 1 / sqrt(256)

    // Each lane owns 8 dims: d_base = tiisg * 8 (8 contiguous floats = 2 float4s!)
    const uint d_base = (uint)tiisg * 8u;
    float q0[8];
    device const float * qp = q_in + h * 256u + d_base;
    for (int i = 0; i < 8; i++) q0[i] = qp[i];

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float o_sg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint t = sgitg; t < seq_len; t += 8u) {
        const uint64_t kv_off = ((uint64_t)t * N_HEAD_KV + hkv) * 256u + d_base;
        device const half4 * kp = (device const half4 *)(k_cache + kv_off);
        float4 k0 = float4(kp[0]);
        float4 k1 = float4(kp[1]);
        float dot_p =
            q0[0]*k0.x + q0[1]*k0.y + q0[2]*k0.z + q0[3]*k0.w +
            q0[4]*k1.x + q0[5]*k1.y + q0[6]*k1.z + q0[7]*k1.w;
        float score = simd_sum(dot_p) * kq_scale;

        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float p_val = exp(score - m_new);
        l_sg = l_sg * alpha + p_val;
        m_sg = m_new;

        device const half4 * vp = (device const half4 *)(v_cache + kv_off);
        float4 v0 = float4(vp[0]);
        float4 v1 = float4(vp[1]);
        o_sg[0] = o_sg[0] * alpha + p_val * v0.x;
        o_sg[1] = o_sg[1] * alpha + p_val * v0.y;
        o_sg[2] = o_sg[2] * alpha + p_val * v0.z;
        o_sg[3] = o_sg[3] * alpha + p_val * v0.w;
        o_sg[4] = o_sg[4] * alpha + p_val * v1.x;
        o_sg[5] = o_sg[5] * alpha + p_val * v1.y;
        o_sg[6] = o_sg[6] * alpha + p_val * v1.z;
        o_sg[7] = o_sg[7] * alpha + p_val * v1.w;
    }

    // Merge 8 simdgroups via threadgroup memory
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][256];
    if (tiisg == 0) {
        tg_m[sgitg] = m_sg;
        tg_l[sgitg] = l_sg;
    }
    for (int i = 0; i < 8; i++) tg_o[sgitg][d_base + (uint)i] = o_sg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Every threadgroup lane lid=0..255 computes 1 dim of final output!
    float gmax = -INFINITY;
    for (int s = 0; s < 8; s++) gmax = max(gmax, tg_m[s]);
    float gsum = 0.0f;
    float gval = 0.0f;
    for (int s = 0; s < 8; s++) {
        if (tg_l[s] > 0.0f) {
            float w = exp(tg_m[s] - gmax);
            gsum += tg_l[s] * w;
            gval += tg_o[s][lid] * w;
        }
    }
    float out_v = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    float gate_s = 1.0f / (1.0f + exp(-gate_in[h * 256u + lid]));
    dst[h * 256u + lid] = out_v * gate_s;
}

// ---------------------------------------------------------------------------
// 9b. Grouped Split-KV Flash-Decode (Iter 5)
//     Stage 1: Grid = (4 KV_heads, P_splits, 1), TG = (32, 6, 1) -> 6 query heads share 1 KV load!
//     Stage 2: Grid = (24, 1, 1), TG = (256, 1, 1) -> Logsumexp merge + sigmoid gate!
// ---------------------------------------------------------------------------
kernel void attn_gqa_split_kv(
    device const float * q_in      [[buffer(0)]], // [24 * 256]
    device const half  * k_cache   [[buffer(1)]], // [max_ctx * 4 * 256]
    device const half  * v_cache   [[buffer(2)]], // [max_ctx * 4 * 256]
    device       float * part_buf  [[buffer(3)]], // [24*P*256 (O), 24*P (M), 24*P (L)]
    constant     uint2 & params    [[buffer(4)]], // .x = seq_len, .y = P_splits
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint seq_len = params.x;
    const uint P = params.y;
    const uint hkv = tgpig.x;
    const uint sp = tgpig.y;
    const uint hq = hkv * GQA + (uint)sgitg;
    const float kq_scale = 1.0f / 16.0f;

    const uint d_base = (uint)tiisg * 8u;
    device const float4 * qp4 = (device const float4 *)(q_in + hq * 256u + d_base);
    float4 qa = qp4[0], qb = qp4[1];
    float q0[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float o_sg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint split_stride = (seq_len + P - 1u) / P;
    const uint t_start = sp * split_stride;
    const uint t_end = min(seq_len, t_start + split_stride);

    threadgroup uint4 kv_sh[2][KV_ROWS][32];
    const uint row = (uint)sgitg % KV_ROWS;
    const uint is_v = (uint)sgitg / KV_ROWS;

    for (uint t = t_start; t < t_end; t += KV_ROWS) {
        const uint load_t = t + row;
        if (load_t < t_end) {
            const uint64_t kv_off = ((uint64_t)load_t * N_HEAD_KV + hkv) * 256u + (uint64_t)d_base;
            kv_sh[is_v][row][tiisg] = (is_v == 0u)
                ? *(device const uint4 *)(k_cache + kv_off)
                : *(device const uint4 *)(v_cache + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nb = min(KV_ROWS, t_end - t);
        for (uint b = 0u; b < nb; b++) {
            uint4 ku = kv_sh[0][b][tiisg];
            float4 k0 = float4(as_type<half4>(ku.xy));
            float4 k1 = float4(as_type<half4>(ku.zw));
            float dot_p =
                q0[0]*k0.x + q0[1]*k0.y + q0[2]*k0.z + q0[3]*k0.w +
                q0[4]*k1.x + q0[5]*k1.y + q0[6]*k1.z + q0[7]*k1.w;
            float score = simd_sum(dot_p) * kq_scale;

            float m_new = max(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
            float p_val = exp(score - m_new);
            l_sg = l_sg * alpha + p_val;
            m_sg = m_new;

            uint4 vu = kv_sh[1][b][tiisg];
            float4 v0 = float4(as_type<half4>(vu.xy));
            float4 v1 = float4(as_type<half4>(vu.zw));
            o_sg[0] = o_sg[0] * alpha + p_val * v0.x;
            o_sg[1] = o_sg[1] * alpha + p_val * v0.y;
            o_sg[2] = o_sg[2] * alpha + p_val * v0.z;
            o_sg[3] = o_sg[3] * alpha + p_val * v0.w;
            o_sg[4] = o_sg[4] * alpha + p_val * v1.x;
            o_sg[5] = o_sg[5] * alpha + p_val * v1.y;
            o_sg[6] = o_sg[6] * alpha + p_val * v1.z;
            o_sg[7] = o_sg[7] * alpha + p_val * v1.w;
        }
        if (t + KV_ROWS < t_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint slot = hq * P + sp;
    const uint ml_off = N_HEAD * P * 256u;
    if (tiisg == 0) {
        part_buf[ml_off + slot] = m_sg;
        part_buf[ml_off + N_HEAD * P + slot] = l_sg;
    }
    device float4 * po = (device float4 *)(part_buf + slot * 256u + d_base);
    po[0] = float4(o_sg[0], o_sg[1], o_sg[2], o_sg[3]);
    po[1] = float4(o_sg[4], o_sg[5], o_sg[6], o_sg[7]);
}

kernel void attn_gqa_split_merge(
    device const float * part_buf [[buffer(0)]],
    device const float * gate_in  [[buffer(1)]],
    device       float * dst      [[buffer(2)]],
    constant     uint  & P        [[buffer(3)]],
    uint h   [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    const uint ml_off = N_HEAD * P * 256u;
    threadgroup float sh_m[32];
    threadgroup float sh_l[32];
    if (lid < P) {
        uint slot = h * P + lid;
        sh_m[lid] = part_buf[ml_off + slot];
        sh_l[lid] = part_buf[ml_off + N_HEAD * P + slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = -INFINITY;
    for (uint s = 0u; s < P; s++) gmax = max(gmax, sh_m[s]);
    float gsum = 0.0f;
    float gval = 0.0f;
    for (uint s = 0u; s < P; s++) {
        if (sh_l[s] > 0.0f) {
            float w = exp(sh_m[s] - gmax);
            gsum += sh_l[s] * w;
            gval += part_buf[(h * P + s) * 256u + lid] * w;
        }
    }
    float out_v = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    float gate_s = 1.0f / (1.0f + exp(-gate_in[h * 256u + lid]));
    dst[h * 256u + lid] = out_v * gate_s;
}

// ---------------------------------------------------------------------------
// 10. GPU Parallel Argmax over logits[N] -> u32 token ID
//     2-stage or 1-stage: 256 TGs reduce to 256 partials, then TG 0? Single kernel wait:
//     Actually stage 1 (256 TGs) -> partials[256], stage 2 (1 TG of 256) -> out_id!
// ---------------------------------------------------------------------------
struct ArgmaxPair {
    float val;
    uint  idx;
};

kernel void argmax_stage1(
    device const float      * logits [[buffer(0)]],
    device       ArgmaxPair * part   [[buffer(1)]],
    constant     uint       & N      [[buffer(2)]],
    uint gid   [[thread_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg    [[threadgroup_position_in_grid]],
    uint grid  [[threads_per_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = gid; i < N; i += grid) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        uint  oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float shv[8];
    threadgroup uint  shi[8];
    if (tiisg == 0) { shv[sgitg] = best_v; shi[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float fv = shv[0]; uint fi = shi[0];
        for (int s = 1; s < 8; s++) {
            if (shv[s] > fv || (shv[s] == fv && shi[s] < fi)) { fv = shv[s]; fi = shi[s]; }
        }
        part[tg] = ArgmaxPair{fv, fi};
    }
}

kernel void argmax_stage2(
    device const ArgmaxPair * part   [[buffer(0)]],
    device       uint       * out_id [[buffer(1)]],
    constant     uint       & n_part [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float shv[256];
    threadgroup uint  shi[256];
    if (lid < n_part) {
        shv[lid] = part[lid].val;
        shi[lid] = part[lid].idx;
    } else {
        shv[lid] = -INFINITY;
        shi[lid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (lid < off) {
            float ov = shv[lid + off];
            uint  oi = shi[lid + off];
            if (ov > shv[lid] || (ov == shv[lid] && oi < shi[lid])) {
                shv[lid] = ov;
                shi[lid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) out_id[0] = shi[0];
}

// ===========================================================================
// 11. Batched Prompt Prefill Kernels (B <= 32 tokens per batch, Iter 6b)
// ===========================================================================

kernel void embed_q2_0_inv_had_batch(
    device const char  * src0    [[buffer(0)]],
    device const float * signs   [[buffer(1)]],
    device const uint  * tok_ids [[buffer(2)]],
    device       float * dst     [[buffer(3)]], // [M * K]
    constant     uint  & K       [[buffer(4)]], // 5120
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = block_1024, .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint tg = tgpig.x;
    const uint m  = tgpig.y;
    const uint tok = tok_ids[m];
    const uint nb = K / 64u;
    device const block_q2_0 * row = (device const block_q2_0 *)(src0 + (uint64_t)tok * nb * sizeof(block_q2_0));

    const uint base = tg * HAD_BLK + lid * 4u;
    const uint ib = base / 64u;
    const uint j = base & 63u;
    const float d = float(row[ib].d);
    const uint8_t byte = row[ib].qs[j >> 2u];
    float4 v = float4(
        float(int( byte       & 3u) - 1),
        float(int((byte >> 2) & 3u) - 1),
        float(int((byte >> 4) & 3u) - 1),
        float(int((byte >> 6) & 3u) - 1)
    ) * d;

    HAD_TRANSFORM(v);

    device const float4 * sp4 = (device const float4 *)(signs + base);
    device       float4 * dp4 = (device       float4 *)(dst + (uint64_t)m * K + base);
    dp4[0] = v * sp4[0];
}

kernel void rmsnorm_add_batch_f32(
    device const float * inp   [[buffer(0)]], // [M * N]
    device const float * add_x [[buffer(1)]], // [M * N]
    device const float * w     [[buffer(2)]], // [N]
    device       float * res   [[buffer(3)]], // [M * N]
    device       float * out   [[buffer(4)]], // [M * N]
    constant     float & eps   [[buffer(5)]],
    constant     uint2 & args  [[buffer(6)]], // N, do_add
    uint2 tgpig [[threadgroup_position_in_grid]], // .y = m
    uint lid    [[thread_index_in_threadgroup]],
    uint tiisg  [[thread_index_in_simdgroup]],
    uint sgitg  [[simdgroup_index_in_threadgroup]]
) {
    const uint N4 = args.x >> 2u;
    const bool do_add = (args.y != 0u);
    const uint64_t m_off4 = (uint64_t)tgpig.y * N4;
    device const float4 * inp4 = (device const float4 *)inp + m_off4;
    device const float4 * add4 = (device const float4 *)add_x + m_off4;
    device const float4 * w4   = (device const float4 *)w;
    device       float4 * res4 = (device       float4 *)res + m_off4;
    device       float4 * out4 = (device       float4 *)out + m_off4;

    float ss = 0.0f;
    for (uint i = lid; i < N4; i += 256u) {
        float4 v = inp4[i];
        if (do_add) {
            v += add4[i];
            res4[i] = v;
        }
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = (sh[0] + sh[1] + sh[2] + sh[3]) + (sh[4] + sh[5] + sh[6] + sh[7]);
        sh[0] = rsqrt(tot / float(args.x) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    device const float4 * src4 = do_add ? (device const float4 *)res4 : inp4;
    for (uint i = lid; i < N4; i += 256u) {
        out4[i] = src4[i] * inv * w4[i];
    }
}

kernel void hadamard_fwd_batch_f32(
    device const float * inp    [[buffer(0)]], // [M * N]
    device const float * aux    [[buffer(1)]], // [M * N]
    device const float * signs  [[buffer(2)]], // [N]
    device       float * out    [[buffer(3)]], // [M * N]
    constant     uint2 & params [[buffer(4)]], // .x = mode, .y = N
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = block_1024, .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint mode = params.x;
    const uint N = params.y;
    const uint base = tgpig.x * HAD_BLK + lid * 4u;
    const uint64_t m_off = (uint64_t)tgpig.y * N;
    float4 v;

    if (mode == 1u) {
        float4 g = *(device const float4 *)(inp + m_off + base);
        float4 u = *(device const float4 *)(aux + m_off + base);
        float4 s = *(device const float4 *)(signs + base);
        v = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w)) * u * s;
    } else if (mode == 3u) {
        v = *(device const float4 *)(inp + m_off + base);
    } else {
        v = *(device const float4 *)(inp + m_off + base) * *(device const float4 *)(signs + base);
    }

    HAD_TRANSFORM(v);
    *(device float4 *)(out + m_off + base) = v;
}

// Same as hadamard_fwd_batch_f32, plus an f16 copy of the output (prefill GEMM input).
kernel void hadamard_fwd_batch_dual(
    device const float * inp    [[buffer(0)]], // [M * N]
    device const float * aux    [[buffer(1)]], // [M * N]
    device const float * signs  [[buffer(2)]], // [N]
    device       float * out    [[buffer(3)]], // [M * N]
    constant     uint2 & params [[buffer(4)]], // .x = mode, .y = N
    device       half  * out_h  [[buffer(5)]], // [M * N] f16 copy for mm_pq2_h64
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = block_1024, .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint mode = params.x;
    const uint N = params.y;
    const uint base = tgpig.x * HAD_BLK + lid * 4u;
    const uint64_t m_off = (uint64_t)tgpig.y * N;
    float4 v;

    if (mode == 1u) {
        float4 g = *(device const float4 *)(inp + m_off + base);
        float4 u = *(device const float4 *)(aux + m_off + base);
        float4 s = *(device const float4 *)(signs + base);
        v = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w)) * u * s;
    } else if (mode == 3u) {
        v = *(device const float4 *)(inp + m_off + base);
    } else {
        v = *(device const float4 *)(inp + m_off + base) * *(device const float4 *)(signs + base);
    }

    HAD_TRANSFORM(v);
    *(device float4 *)(out + m_off + base) = v;
    *(device half4 *)(out_h + m_off + base) = half4(v);
}

kernel void hadamard_fwd_batch_f16(
    device const float * inp    [[buffer(0)]], // [M * N]
    device const float * aux    [[buffer(1)]], // [M * N]
    device const float * signs  [[buffer(2)]], // [N]
    device       half  * out_h  [[buffer(3)]], // [M * N]
    constant     uint2 & params [[buffer(4)]], // .x = mode, .y = N
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = block_1024, .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint mode = params.x;
    const uint N = params.y;
    const uint base = tgpig.x * HAD_BLK + lid * 4u;
    const uint64_t m_off = (uint64_t)tgpig.y * N;
    float4 v;

    if (mode == 1u) {
        float4 g = *(device const float4 *)(inp + m_off + base);
        float4 u = *(device const float4 *)(aux + m_off + base);
        float4 s = *(device const float4 *)(signs + base);
        v = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w)) * u * s;
    } else if (mode == 3u) {
        v = *(device const float4 *)(inp + m_off + base);
    } else {
        v = *(device const float4 *)(inp + m_off + base) * *(device const float4 *)(signs + base);
    }

    HAD_TRANSFORM(v);
    *(device half4 *)(out_h + m_off + base) = half4(v);
}

// Hardware 8x8 MMA, BN=64, BK=32. Short batches partition only the weight rows.
template <uint BM>
inline void mul_mm_pq2_vt8(
    device const uint4 * w_qs,
    device const half4 * w_scales,
    device const float * x_mat, // [M * K]
    device       float * dst,   // [M * N]
    constant     uint3 & dims,  // K, N, M
    uint3  tgpig,
    uint   lid,
    ushort tiisg,
    ushort sgitg,
    threadgroup uint * sh_raw
) {
    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint nb = K / 128u;
    const uint sg_base = tgpig.x * 8u;
    const uint m_start = tgpig.y * BM;
    const uint n_start = tgpig.x * 64u;
    if (n_start >= N || m_start >= M) return;

    constexpr uint M_GROUPS = BM == 64u ? 2u : 1u;
    constexpr uint TOKENS_PER_GROUP = BM / M_GROUPS;
    constexpr uint M_TILES = TOKENS_PER_GROUP / 8u;
    constexpr uint N_TILES = BM == 64u ? 4u : 2u;
    threadgroup half * sa = (threadgroup half *)sh_raw;
    threadgroup half * sb = (threadgroup half *)(sh_raw + 1280);

    simdgroup_float8x8 acc[M_TILES][N_TILES];
    for (uint im = 0; im < M_TILES; im++)
        for (uint in = 0; in < N_TILES; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half2 bias = half2(1025.0h);
    const uint it_off = (tiisg >> 4u);
    const uint r8     = (tiisg & 7u);
    const uint p_start = ((tiisg >> 3u) & 1u) * 4u;
    const uint k_off_sa = it_off * 16u + p_start * 2u;
    const uint b_m0 = lid >> 3u;
    const uint b_k4 = (lid & 7u) * 4u;
    const uint sg_m = BM == 64u ? (uint)sgitg >> 1u : 0u;
    const uint sg_n = BM == 64u ? (uint)sgitg & 1u : (uint)sgitg;
    const uint sg_n_start = sg_n * N_TILES * 8u;

    const uint my_sg0 = sg_base + (uint)sgitg * 2u;
    const uint my_sg1 = my_sg0 + 1u;
    device const uint * q_ptr0 = (device const uint *)(w_qs + ((uint64_t)my_sg0 * nb) * 16u);
    device const uint * q_ptr1 = (device const uint *)(w_qs + ((uint64_t)my_sg1 * nb) * 16u);
    device const half * s_ptr0 = (device const half *)(w_scales + ((uint64_t)my_sg0 * nb) * 2u);
    device const half * s_ptr1 = (device const half *)(w_scales + ((uint64_t)my_sg1 * nb) * 2u);

    for (uint ib = 0u; ib < nb; ib++) {
        const half sc0 = s_ptr0[ib * 8u + r8];
        const half sc1 = s_ptr1[ib * 8u + r8];
        for (uint sub = 0u; sub < 4u; sub++) {
            const uint it = sub * 2u + it_off;
            {
                const uint w = q_ptr0[(ib * 8u + it) * 8u + r8] >> (p_start * 2u);
                threadgroup half4 * da = (threadgroup half4 *)(sa + ((uint)sgitg * 16u + r8) * 40u + k_off_sa);
                da[0] = half4(
                    (as_type<half2>(( w       & 0x00030003u) | 0x64006400u) - bias) * sc0,
                    (as_type<half2>(((w >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc0);
                da[1] = half4(
                    (as_type<half2>(((w >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc0,
                    (as_type<half2>(((w >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc0);
            }
            {
                const uint w = q_ptr1[(ib * 8u + it) * 8u + r8] >> (p_start * 2u);
                threadgroup half4 * da = (threadgroup half4 *)(sa + ((uint)sgitg * 16u + 8u + r8) * 40u + k_off_sa);
                da[0] = half4(
                    (as_type<half2>(( w       & 0x00030003u) | 0x64006400u) - bias) * sc1,
                    (as_type<half2>(((w >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc1);
                da[1] = half4(
                    (as_type<half2>(((w >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc1,
                    (as_type<half2>(((w >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc1);
            }

            const uint k_base = ib * 128u + sub * 32u + b_k4;
            for (uint mr = b_m0; mr < BM; mr += 16u) {
                if (m_start + mr < M) {
                    float4 xv = *(device const float4 *)(x_mat + (uint64_t)(m_start + mr) * K + k_base);
                    *(threadgroup half4 *)(sb + mr * 40u + b_k4) = half4(xv);
                } else {
                    *(threadgroup half4 *)(sb + mr * 40u + b_k4) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ma[M_TILES], mb[N_TILES];
                for (uint im = 0u; im < M_TILES; im++) simdgroup_load(ma[im], sb + (sg_m * TOKENS_PER_GROUP + im * 8u) * 40u + ks, 40u);
                for (uint in = 0u; in < N_TILES; in++) simdgroup_load(mb[in], sa + (sg_n_start + in * 8u) * 40u + ks, 40u, ulong2(0,0), true);
                for (uint im = 0u; im < M_TILES; im++)
                    for (uint in = 0u; in < N_TILES; in++)
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * sc_buf = (threadgroup float *)sh_raw;
    for (uint m_group = 0u; m_group < M_GROUPS; m_group++) {
        if (sg_m == m_group) {
            for (uint im = 0u; im < M_TILES; im++)
                for (uint in = 0u; in < N_TILES; in++)
                    simdgroup_store(acc[im][in], sc_buf + (im * 8u) * 64u + (sg_n_start + in * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < TOKENS_PER_GROUP * 64u; i += 128u) {
            uint rm = i >> 6u;
            uint cn = i & 63u;
            uint gm = m_start + m_group * TOKENS_PER_GROUP + rm;
            if (gm < M && n_start + cn < N) dst[(uint64_t)gm * N + n_start + cn] = sc_buf[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Staging uses a padded 40-half stride. The output writeback reuses that memory.
#define PQ2_MATMUL_KERNEL(NAME, BM)                                                    \
kernel void NAME(                                                                      \
    device const uint4 * w_qs     [[buffer(0)]],                                       \
    device const half4 * w_scales [[buffer(1)]],                                       \
    device const float * x_mat    [[buffer(2)]],                                       \
    device       float * dst      [[buffer(3)]],                                       \
    constant     uint3 & dims     [[buffer(4)]],                                       \
    uint3  tgpig [[threadgroup_position_in_grid]],                                     \
    uint   lid   [[thread_index_in_threadgroup]],                                      \
    ushort tiisg [[thread_index_in_simdgroup]],                                        \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                                    \
) {                                                                                   \
    constexpr uint INPUT_WORDS = (64u + BM) * 20u;                                     \
    constexpr uint OUTPUT_WORDS = (BM < 32u ? BM : 32u) * 64u;                         \
    threadgroup uint scratch[INPUT_WORDS > OUTPUT_WORDS ? INPUT_WORDS : OUTPUT_WORDS];  \
    mul_mm_pq2_vt8<BM>(w_qs, w_scales, x_mat, dst, dims, tgpig, lid, tiisg, sgitg, scratch); \
}

PQ2_MATMUL_KERNEL(mul_mm_pq2_vt8_bm8_f32,  8u)
PQ2_MATMUL_KERNEL(mul_mm_pq2_vt8_bm16_f32, 16u)
PQ2_MATMUL_KERNEL(mul_mm_pq2_vt8_bm32_f32, 32u)
PQ2_MATMUL_KERNEL(mul_mm_pq2_vt8_f32,      64u)
#undef PQ2_MATMUL_KERNEL

// Up to sixteen tokens and 32 output rows per group. Unpack one PQ2 block into
// shared half tiles and reuse it across token rows.
template <uint BM>
inline void mul_mm_pq2_bk128(
    device const uint4 * w_qs,
    device const half4 * w_scales,
    device const float * x_mat,
    device float * dst,
    constant uint3 & dims,
    uint tg,
    uint lid,
    threadgroup half * weight_tile,
    threadgroup half * activation_tile
) {
    constexpr uint stride = 136u;
    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint nb = K / 128u;
    const uint group = lid >> 5u;
    const uint lane = lid & 31u;
    const uint row = lane & 7u;
    const uint row_tile = tg * 4u + group;
    const uint k_word = lane >> 3u;

    simdgroup_float8x8 acc[BM / 8u];
    for (uint t = 0; t < BM / 8u; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const half2 bias(1025.0h);
    const uint activation_row = lid >> 5u;
    const uint activation_k = (lid & 31u) * 4u;
    const uint64_t row_block = (uint64_t)row_tile * nb;
    const device uint * quant = (device const uint *)w_qs;
    const device half * scales = (device const half *)w_scales;

    for (uint ib = 0; ib < nb; ++ib) {
        half scale = scales[(row_block + ib) * 8u + row];
        for (uint widx = k_word; widx < 8u; widx += 4u) {
            uint word = quant[((row_block + ib) * 8u + widx) * 8u + row];
            threadgroup half4 * d = (threadgroup half4 *)(weight_tile + (group * 8u + row) * stride + widx * 16u);
            d[0] = half4((as_type<half2>(( word        & 0x00030003u) | 0x64006400u) - bias) * scale,
                         (as_type<half2>(((word >> 2u) & 0x00030003u) | 0x64006400u) - bias) * scale);
            d[1] = half4((as_type<half2>(((word >> 4u) & 0x00030003u) | 0x64006400u) - bias) * scale,
                         (as_type<half2>(((word >> 6u) & 0x00030003u) | 0x64006400u) - bias) * scale);
            d[2] = half4((as_type<half2>(((word >> 8u) & 0x00030003u) | 0x64006400u) - bias) * scale,
                         (as_type<half2>(((word >> 10u) & 0x00030003u) | 0x64006400u) - bias) * scale);
            d[3] = half4((as_type<half2>(((word >> 12u) & 0x00030003u) | 0x64006400u) - bias) * scale,
                         (as_type<half2>(((word >> 14u) & 0x00030003u) | 0x64006400u) - bias) * scale);
        }
        for (uint m = activation_row; m < BM; m += 4u) {
            half4 value(0.0h);
            if (m < M) value = half4(*(device const float4 *)(x_mat + (uint64_t)m * K + ib * 128u + activation_k));
            *(threadgroup half4 *)(activation_tile + m * stride + activation_k) = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 128u; k += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(b, weight_tile + group * 8u * stride + k, stride, ulong2(0, 0), true);
            for (uint t = 0; t < BM / 8u; t++) {
                simdgroup_load(a, activation_tile + t * 8u * stride + k, stride);
                simdgroup_multiply_accumulate(acc[t], a, b, acc[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (M == BM) {
        for (uint t = 0; t < BM / 8u; t++) simdgroup_store(acc[t], dst + (uint64_t)t * 8u * N + row_tile * 8u, N);
    } else {
        threadgroup float * out_tile = (threadgroup float *)weight_tile;
        for (uint t = 0; t < BM / 8u; t++) simdgroup_store(acc[t], out_tile + t * 8u * 32u + group * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < M * 32u; i += 128u) {
            dst[(uint64_t)(i >> 5u) * N + tg * 32u + (i & 31u)] = out_tile[i];
        }
    }
}

#define PQ2_WIDE_TILE(NAME, BM) \
kernel void NAME( \
    device const uint4 * w_qs [[buffer(0)]], \
    device const half4 * w_scales [[buffer(1)]], \
    device const float * x_mat [[buffer(2)]], \
    device float * dst [[buffer(3)]], \
    constant uint3 & dims [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], \
    uint lid [[thread_index_in_threadgroup]] \
) { \
    alignas(16) threadgroup half weight_tile[32u * 136u]; \
    alignas(16) threadgroup half activation_tile[BM * 136u]; \
    mul_mm_pq2_bk128<BM>(w_qs, w_scales, x_mat, dst, dims, tg, lid, weight_tile, activation_tile); \
}

PQ2_WIDE_TILE(mul_mm_pq2_bm8_bk128, 8u)
PQ2_WIDE_TILE(mul_mm_pq2_bm16_bk128, 16u)
#undef PQ2_WIDE_TILE

kernel void mul_mm_f32_pair(
    device const float4 * w_a   [[buffer(0)]],
    device const float4 * w_b   [[buffer(1)]],
    device const float4 * x4    [[buffer(2)]], // [M * K/4]
    device       float  * dst_a [[buffer(3)]], // [M * N]
    device       float  * dst_b [[buffer(4)]], // [M * N]
    constant     uint3  & dims  [[buffer(5)]], // K/4, N, M (M <= 32)
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = row, .y = m_blk (8 tokens)
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K4 = dims.x;
    const uint N  = dims.y;
    const uint M  = dims.z;
    const uint row = tgpig.x;
    const uint m_base = tgpig.y * 8u;
    if (row >= N || m_base >= M) return;
    const uint m_cnt = min(8u, M - m_base);

    device const float4 * wa = w_a + (uint64_t)row * K4;
    device const float4 * wb = w_b + (uint64_t)row * K4;

    float2 acc[8];
    for (uint mc = 0u; mc < 8u; mc++) acc[mc] = float2(0.0f);

    for (uint i = lid; i < K4; i += 128u) {
        float4 va = wa[i];
        float4 vb = wb[i];
        for (uint mc = 0u; mc < m_cnt; mc++) {
            float4 xv = x4[(uint64_t)(m_base + mc) * K4 + i];
            acc[mc].x += dot(va, xv);
            acc[mc].y += dot(vb, xv);
        }
    }

    threadgroup float2 sh[4][8];
    for (uint mc = 0u; mc < m_cnt; mc++) {
        float ax = simd_sum(acc[mc].x);
        float ay = simd_sum(acc[mc].y);
        if (tiisg == 0) sh[sgitg][mc] = float2(ax, ay);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < m_cnt) {
        float2 tot = sh[0][lid] + sh[1][lid] + sh[2][lid] + sh[3][lid];
        dst_a[(uint64_t)(m_base + lid) * N + row] = tot.x;
        dst_b[(uint64_t)(m_base + lid) * N + row] = tot.y;
    }
}

kernel void gdn_conv_silu_batch(
    device const float  * qkv_in     [[buffer(0)]], // [M * conv_dim]
    device const float4 * conv_w     [[buffer(1)]], // [conv_dim]
    device       float4 * conv_state [[buffer(2)]], // [conv_dim]
    device       float  * conv_out   [[buffer(3)]], // [M * conv_dim]
    constant     uint3  & params     [[buffer(4)]], // conv_dim, M, save checkpoints
    device       float4 * checkpoints [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint conv_dim = params.x;
    const uint M = params.y;
    if (gid >= conv_dim) return;
    float4 w = conv_w[gid];
    float4 s = conv_state[gid];
    for (uint m = 0u; m < M; m++) {
        float x = qkv_in[(uint64_t)m * conv_dim + gid];
        float4 inp = float4(s.x, s.y, s.z, x);
        float acc = dot(inp, w);
        conv_out[(uint64_t)m * conv_dim + gid] = silu_f32(acc);
        s = float4(s.y, s.z, x, 0.0f);
        if (m < params.z) checkpoints[(uint64_t)m * conv_dim + gid] = s;
    }
    conv_state[gid] = s;
}

kernel void gdn_qk_l2norm_batch(
    device       float * qkv_conv [[buffer(0)]], // [M * 10240]
    constant     float & eps      [[buffer(1)]],
    constant     uint  & conv_dim [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = head (0..31), .y = m
    uint lid   [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    device float * p = qkv_conv + (uint64_t)tgpig.y * conv_dim + tgpig.x * 128u;
    float v = p[lid];
    float ss = simd_sum(v * v);
    threadgroup float sh[4];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        sh[0] = rsqrt(sh[0] + sh[1] + sh[2] + sh[3] + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p[lid] = v * sh[0];
}

kernel void gdn_recurrence_batch(
    device const float * qkv_conv [[buffer(0)]], // [M * 10240]
    device const float * alpha    [[buffer(1)]], // [M * 48]
    device const float * beta     [[buffer(2)]], // [M * 48]
    device const float * ssm_a    [[buffer(3)]], // [48]
    device const float * dt_bias  [[buffer(4)]], // [48]
    device       half  * state    [[buffer(5)]], // [48 * 128 * 128]
    device       float * dst      [[buffer(6)]], // [M * 48 * 128]
    constant     uint3 & params   [[buffer(7)]], // conv_dim, M, save checkpoints
    device       half * checkpoints [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]], // x: 0..31, y: 0..47
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint conv_dim = params.x;
    const uint M   = params.y;
    const uint h   = tgpig.y;
    const uint hk  = h % N_KH;
    const uint i20 = tgpig.x * 4u + sgitg;
    if (i20 >= 128u) return;

    device half * s_ptr = state + (h * 128u + i20) * 128u;
    float s0 = float(s_ptr[tiisg +  0u]);
    float s1 = float(s_ptr[tiisg + 32u]);
    float s2 = float(s_ptr[tiisg + 64u]);
    float s3 = float(s_ptr[tiisg + 96u]);

    const float a_w  = ssm_a[h];
    const float bias = dt_bias[h];
    const float scale = 1.0f / sqrt(128.0f);

    for (uint m = 0u; m < M; m++) {
        device const float * base_qkv = qkv_conv + (uint64_t)m * conv_dim;
        device const float * q_ptr = base_qkv + hk * 128u;
        device const float * k_ptr = base_qkv + GDN_KOFF + hk * 128u;
        device const float * v_ptr = base_qkv + GDN_VOFF + h * 128u;

        const float x_a = alpha[m * N_VH + h] + bias;
        const float sp  = (x_a > 20.0f) ? x_a : log(1.0f + exp(x_a));
        const float g_exp = exp(a_w * sp);
        const float b_sig = 1.0f / (1.0f + exp(-beta[m * N_VH + h]));

        s0 *= g_exp; s1 *= g_exp; s2 *= g_exp; s3 *= g_exp;
        const float k0 = k_ptr[tiisg +  0u];
        const float k1 = k_ptr[tiisg + 32u];
        const float k2 = k_ptr[tiisg + 64u];
        const float k3 = k_ptr[tiisg + 96u];

        float sk = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float d  = (v_ptr[i20] - sk) * b_sig;

        s0 += k0 * d;
        s1 += k1 * d;
        s2 += k2 * d;
        s3 += k3 * d;

        float y = simd_sum(
            s0 * q_ptr[tiisg +  0u] +
            s1 * q_ptr[tiisg + 32u] +
            s2 * q_ptr[tiisg + 64u] +
            s3 * q_ptr[tiisg + 96u]
        ) * scale;

        s0 = float((half)s0);
        s1 = float((half)s1);
        s2 = float((half)s2);
        s3 = float((half)s3);

        if (m < params.z) {
            const uint offset = (m * N_VH + h) * 128u * 128u + i20 * 128u;
            checkpoints[offset + tiisg] = (half)s0;
            checkpoints[offset + tiisg + 32u] = (half)s1;
            checkpoints[offset + tiisg + 64u] = (half)s2;
            checkpoints[offset + tiisg + 96u] = (half)s3;
        }

        if (tiisg == 0) {
            dst[(uint64_t)m * D_INNER + h * 128u + i20] = y;
        }
    }

    s_ptr[tiisg +  0u] = (half)s0;
    s_ptr[tiisg + 32u] = (half)s1;
    s_ptr[tiisg + 64u] = (half)s2;
    s_ptr[tiisg + 96u] = (half)s3;
}

kernel void gdn_norm_gated_batch(
    device const float * gdn_y    [[buffer(0)]], // [M * 6144]
    device const float * z_gate   [[buffer(1)]], // [M * 6144]
    device const float * ssm_norm [[buffer(2)]], // [128]
    device const float * signs    [[buffer(3)]], // [6144]
    device       float * dst      [[buffer(4)]], // [M * 6144]
    constant     float & eps      [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = head (0..47), .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tgpig.x;
    const uint m    = tgpig.y;
    const uint local_idx = head * 128u + lid;
    const uint64_t idx = (uint64_t)m * D_INNER + local_idx;
    float v = gdn_y[idx];
    float ss = simd_sum(v * v);
    threadgroup float sh[4];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        sh[0] = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / 128.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gk = head % N_KH;
    const uint r_rep = head / N_KH;
    const uint hp = gk * VH_PER_KH + r_rep;
    const uint local_dst = hp * 128u + lid;
    float normed = v * sh[0] * ssm_norm[lid];
    dst[(uint64_t)m * D_INNER + local_dst] = (normed * silu_f32(z_gate[idx])) * signs[local_dst];
}

kernel void attn_prep_norm_rope_kv_batch(
    device const float * q_full    [[buffer(0)]], // [M * 12288]
    device const float * k_in      [[buffer(1)]], // [M * 1024]
    device const float * v_in      [[buffer(2)]], // [M * 1024]
    device const float * q_norm_w  [[buffer(3)]], // [256]
    device const float * k_norm_w  [[buffer(4)]], // [256]
    device       float * q_out     [[buffer(5)]], // [M * 6144]
    device       float * gate_out  [[buffer(6)]], // [M * 6144]
    device       half  * k_cache   [[buffer(7)]], // [max_ctx * 4 * 256]
    device       half  * v_cache   [[buffer(8)]], // [max_ctx * 4 * 256]
    constant     uint2 & pos_rope  [[buffer(9)]], // .x = start_pos, .y = rope_dim (64)
    constant     float2& params    [[buffer(10)]],// .x = eps, .y = freq_base
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = h (0..27), .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    uint  tiisg [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgpig.x;
    const uint m = tgpig.y;
    const uint pos = pos_rope.x + m;
    const uint rope_dim = pos_rope.y;
    const float eps = params.x;
    const float freq_base = params.y;

    const bool is_q = (h < N_HEAD);
    const uint hk = h - N_HEAD;
    float x, nw;
    if (is_q) {
        device const float * qm = q_full + (uint64_t)m * (2u * Q_DIM);
        x  = qm[h * 512u + lid];
        gate_out[(uint64_t)m * Q_DIM + h * 256u + lid] = qm[h * 512u + 256u + lid];
        nw = q_norm_w[lid];
    } else {
        x  = k_in[(uint64_t)m * KV_DIM + hk * 256u + lid];
        nw = k_norm_w[lid];
        v_cache[((uint64_t)pos * N_HEAD_KV + hk) * 256u + lid] = (half)v_in[(uint64_t)m * KV_DIM + hk * 256u + lid];
    }

    float ss = simd_sum(x * x);
    threadgroup float sh[256];
    threadgroup float sg_sum[8];
    if (tiisg == 0) sg_sum[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; s++) tot += sg_sum[s];
        sg_sum[0] = rsqrt(tot / 256.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[lid] = x * sg_sum[0] * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh[lid];
    if (lid < rope_dim) {
        uint half_r = rope_dim >> 1u;
        uint ic = (lid < half_r) ? lid : (lid - half_r);
        float iw = float(ic * 2u);
        float theta = float(pos) * pow(freq_base, -iw / float(rope_dim));
        float c = cos(theta);
        float s = sin(theta);
        float x0 = sh[ic];
        float x1 = sh[ic + half_r];
        out_v = (lid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        q_out[(uint64_t)m * Q_DIM + h * 256u + lid] = out_v;
    } else {
        k_cache[((uint64_t)pos * N_HEAD_KV + hk) * 256u + lid] = (half)out_v;
    }
}

kernel void attn_gqa_causal_batch_gated(
    device const float * q_in      [[buffer(0)]], // [M * 6144]
    device const float * gate_in   [[buffer(1)]], // [M * 6144]
    device const half  * k_cache   [[buffer(2)]], // [max_ctx * 4 * 256]
    device const half  * v_cache   [[buffer(3)]], // [max_ctx * 4 * 256]
    device       float * dst       [[buffer(4)]], // [M * 6144]
    constant     uint  & start_pos [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = h (0..23), .y = m
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgpig.x;
    const uint m = tgpig.y;
    const uint seq_len = start_pos + m + 1u;
    const uint hkv = h / GQA;
    const float kq_scale = 1.0f / 16.0f;

    const uint d_base = (uint)tiisg * 8u;
    float q0[8];
    device const float * qp = q_in + (uint64_t)m * Q_DIM + h * 256u + d_base;
    for (int i = 0; i < 8; i++) q0[i] = qp[i];

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float o_sg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint t = sgitg; t < seq_len; t += 8u) {
        const uint64_t kv_off = ((uint64_t)t * N_HEAD_KV + hkv) * 256u + d_base;
        device const half4 * kp = (device const half4 *)(k_cache + kv_off);
        float4 k0 = float4(kp[0]);
        float4 k1 = float4(kp[1]);
        float dot_p =
            q0[0]*k0.x + q0[1]*k0.y + q0[2]*k0.z + q0[3]*k0.w +
            q0[4]*k1.x + q0[5]*k1.y + q0[6]*k1.z + q0[7]*k1.w;
        float score = simd_sum(dot_p) * kq_scale;

        float m_new = max(m_sg, score);
        float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - m_new);
        float p_val = exp(score - m_new);
        l_sg = l_sg * alpha + p_val;
        m_sg = m_new;

        device const half4 * vp = (device const half4 *)(v_cache + kv_off);
        float4 v0 = float4(vp[0]);
        float4 v1 = float4(vp[1]);
        o_sg[0] = o_sg[0] * alpha + p_val * v0.x;
        o_sg[1] = o_sg[1] * alpha + p_val * v0.y;
        o_sg[2] = o_sg[2] * alpha + p_val * v0.z;
        o_sg[3] = o_sg[3] * alpha + p_val * v0.w;
        o_sg[4] = o_sg[4] * alpha + p_val * v1.x;
        o_sg[5] = o_sg[5] * alpha + p_val * v1.y;
        o_sg[6] = o_sg[6] * alpha + p_val * v1.z;
        o_sg[7] = o_sg[7] * alpha + p_val * v1.w;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][256];
    if (tiisg == 0) {
        tg_m[sgitg] = m_sg;
        tg_l[sgitg] = l_sg;
    }
    for (int i = 0; i < 8; i++) tg_o[sgitg][d_base + (uint)i] = o_sg[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = -INFINITY;
    for (int s = 0; s < 8; s++) gmax = max(gmax, tg_m[s]);
    float gsum = 0.0f;
    float gval = 0.0f;
    for (int s = 0; s < 8; s++) {
        if (tg_l[s] > 0.0f) {
            float w = exp(tg_m[s] - gmax);
            gsum += tg_l[s] * w;
            gval += tg_o[s][lid] * w;
        }
    }
    float out_v = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    const uint64_t out_off = (uint64_t)m * Q_DIM + h * 256u + lid;
    float gate_s = 1.0f / (1.0f + exp(-gate_in[out_off]));
    dst[out_off] = out_v * gate_s;
}

// Flash-style prefill attention: TG = (kv head, tile of 8 query rows), 6 simdgroups = 6 Q heads of the GQA group.
template<uint RB>
kernel void attn_gqa_flash_prefill_gated_t(
    device const float * q_in      [[buffer(0)]], // [M * 6144]
    device const float * gate_in   [[buffer(1)]], // [M * 6144]
    device const half  * k_cache   [[buffer(2)]],
    device const half  * v_cache   [[buffer(3)]],
    device       float * dst       [[buffer(4)]], // [M * 6144]
    constant     uint  & start_pos [[buffer(5)]],
    constant     uint  & M         [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = hkv, .y = query tile
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half Ks[32 * 256];
    threadgroup half Vs[32 * 256];
    const uint hkv = tgpig.x;
    const uint m0 = tgpig.y * (8u * RB) + ((uint)sgitg / GQA) * 8u;
    const uint h = hkv * GQA + ((uint)sgitg % GQA);
    const uint tid = (uint)sgitg * 32u + (uint)tiisg;

    const uint qid = (uint)tiisg >> 2;
    const uint fm = (qid & 4u) + (((uint)tiisg >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + ((uint)tiisg & 1u) * 2u;
    const uint mrow = m0 + fm;
    const bool row_ok = mrow < M;
    const uint limit = start_pos + (row_ok ? mrow : (M - 1u)); // last visible key index

    simdgroup_half8x8 Qf[32];
    {
        device const float * qp = q_in + (uint64_t)(row_ok ? mrow : 0u) * Q_DIM + h * 256u + fn;
        for (uint kd = 0; kd < 32; kd++) {
            float2 v = row_ok ? *(device const float2 *)(qp + kd * 8u) : float2(0.0f);
            v *= 0.0625f;
            Qf[kd] = simdgroup_half8x8(0);
            Qf[kd].thread_elements()[0] = (half)v.x;
            Qf[kd].thread_elements()[1] = (half)v.y;
        }
    }

    simdgroup_float8x8 O[32];
    for (uint i = 0; i < 32; i++) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const uint m_hi = min(tgpig.y * (8u * RB) + 8u * RB, M) - 1u;
    const uint kmax = start_pos + m_hi + 1u; // exclusive (TG-wide)
    for (uint kb = 0; kb < kmax; kb += 32u) {
        // stage K and V tiles: 32 keys x 256 halves each = 1024 half8 vectors per tensor
        for (uint i = tid; i < 1024u; i += (GQA * 32u) * RB) {
            uint r = i >> 5, c = (i & 31u) * 8u;
            uint t = kb + r;
            uint4 kv = uint4(0), vv = uint4(0);
            if (t < kmax) {
                uint64_t off = ((uint64_t)t * N_HEAD_KV + hkv) * 256u + c;
                kv = *(device const uint4 *)(k_cache + off);
                vv = *(device const uint4 *)(v_cache + off);
            }
            *(threadgroup uint4 *)(Ks + r * 256u + c) = kv;
            *(threadgroup uint4 *)(Vs + r * 256u + c) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S[4];
        for (uint j = 0; j < 4; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kd = 0; kd < 32; kd++) {
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 Kb;
                simdgroup_load(Kb, Ks + j * 8u * 256u + kd * 8u, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S[j], Qf[kd], Kb, S[j]);
            }
        }

        float sv[8];
        float rmax = -INFINITY;
        for (uint j = 0; j < 4; j++) {
            for (uint e = 0; e < 2; e++) {
                uint t = kb + j * 8u + fn + e;
                float x = S[j].thread_elements()[e];
                x = (t <= limit) ? x : -INFINITY;
                sv[j * 2 + e] = x;
                rmax = max(rmax, x);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)1));
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)8));
        float m_new = max(m_run, rmax);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        m_run = m_new;
        float psum = 0.0f;
        simdgroup_half8x8 P[4];
        for (uint j = 0; j < 4; j++) {
            float p0 = exp(sv[j * 2] - m_new);
            float p1 = exp(sv[j * 2 + 1] - m_new);
            psum += p0 + p1;
            P[j] = simdgroup_half8x8(0);
            P[j].thread_elements()[0] = (half)p0;
            P[j].thread_elements()[1] = (half)p1;
        }
        l_run = l_run * alpha + psum;
        for (uint i = 0; i < 32; i++) {
            O[i].thread_elements()[0] *= alpha;
            O[i].thread_elements()[1] *= alpha;
        }
        for (uint dj = 0; dj < 32; dj++) {
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 Vb;
                simdgroup_load(Vb, Vs + j * 8u * 256u + dj * 8u, 256);
                simdgroup_multiply_accumulate(O[dj], P[j], Vb, O[dj]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    l_run += simd_shuffle_xor(l_run, (ushort)1);
    l_run += simd_shuffle_xor(l_run, (ushort)8);
    if (row_ok) {
        const float inv = 1.0f / l_run;
        for (uint dj = 0; dj < 32; dj++) {
            uint64_t off = (uint64_t)mrow * Q_DIM + h * 256u + dj * 8u + fn;
            float2 g = *(device const float2 *)(gate_in + off);
            float2 o = float2(O[dj].thread_elements()[0], O[dj].thread_elements()[1]) * inv;
            float2 gs = 1.0f / (1.0f + exp(-g));
            *(device float2 *)(dst + off) = o * gs;
        }
    }
}

template [[host_name("attn_gqa_flash_prefill_gated")]] kernel void attn_gqa_flash_prefill_gated_t<1>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("attn_gqa_flash_prefill_gated_rb2")]] kernel void attn_gqa_flash_prefill_gated_t<2>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("attn_gqa_flash_prefill_gated_rb4")]] kernel void attn_gqa_flash_prefill_gated_t<4>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);

// Compare two [n] float buffers: out = {max|a-b|, max|a|, sum (a-b)^2, sum a^2}. One TG of 1024 threads.
kernel void attn_cmp_stats(
    device const float * a [[buffer(0)]], device const float * b [[buffer(1)]],
    constant uint & n [[buffer(2)]], device float * out [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
) {
    float md = 0, ma = 0, sd = 0, sa = 0;
    for (uint i = lid; i < n; i += 1024u) {
        float x = a[i], y = b[i], d = x - y;
        md = max(md, fabs(d)); ma = max(ma, fabs(x)); sd += d * d; sa += x * x;
    }
    md = simd_max(md); ma = simd_max(ma); sd = simd_sum(sd); sa = simd_sum(sa);
    threadgroup float t[4][32];
    if (lane == 0) { t[0][sgi] = md; t[1][sgi] = ma; t[2][sgi] = sd; t[3][sgi] = sa; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (uint i = 0; i < 32; i++) { r0 = max(r0, t[0][i]); r1 = max(r1, t[1][i]); r2 += t[2][i]; r3 += t[3][i]; }
        out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
    }
}

// ===========================================================================
// 12. Speculative T=2 Verification & Ping-Pong Rollback Kernels
// ===========================================================================
kernel void mul_mv_t2_pq2_vt8_f32(
    device const uint4  * w_qs     [[buffer(0)]],
    device const half4  * w_scales [[buffer(1)]],
    device const half4  * x_h4     [[buffer(2)]], // [2 * K/4]
    device       float  * dst      [[buffer(3)]], // [2 * N]
    constant     uint2  & dims     [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint K4 = K >> 2u;
    const uint sg_idx = tgpig.x * 2u + (sgitg >> 1u);
    const uint ab = sgitg & 1u;
    const uint first_row = sg_idx * 8u + ab * 4u;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3;
    const ushort it = tiisg & 7u;

    device const uint4 * t_qs = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half4 * t_sc = w_scales + ((uint64_t)sg_idx * nb) * 2u;

    float4 s0a = float4(0.0f);
    float4 s0b = float4(0.0f);
    const half2 bias = half2(1025.0h);

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = (device const uint4 *)(x_h4 + ib * 32u + it * 4u);
        device const uint4 * xub = (device const uint4 *)(x_h4 + K4 + ib * 32u + it * 4u);
        const uint4 ua0 = xua[0], ua1 = xua[1];
        const uint4 ub0 = xub[0], ub1 = xub[1];
        const half2 x0a = as_type<half2>(ua0.x), x1a = as_type<half2>(ua0.y), x2a = as_type<half2>(ua0.z), x3a = as_type<half2>(ua0.w);
        const half2 x4a = as_type<half2>(ua1.x), x5a = as_type<half2>(ua1.y), x6a = as_type<half2>(ua1.z), x7a = as_type<half2>(ua1.w);
        const half2 x0b = as_type<half2>(ub0.x), x1b = as_type<half2>(ub0.y), x2b = as_type<half2>(ub0.z), x3b = as_type<half2>(ub0.w);
        const half2 x4b = as_type<half2>(ub1.x), x5b = as_type<half2>(ub1.y), x6b = as_type<half2>(ub1.z), x7b = as_type<half2>(ub1.w);

        const uint4 w_a = t_qs[(ib * 8u + it) * 2u + ab];
        const half4 sc0 = t_sc[ib * 2u + ab];

        for (int r = 0; r < 4; r++) {
            uint w = w_a[r];
            half2 aa = half2(0.0h), ab_sum = half2(0.0h);
            half2 v0 = as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias; aa = fma(v0, x0a, aa); ab_sum = fma(v0, x0b, ab_sum);
            half2 v1 = as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v1, x1a, aa); ab_sum = fma(v1, x1b, ab_sum);
            half2 v2 = as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v2, x2a, aa); ab_sum = fma(v2, x2b, ab_sum);
            half2 v3 = as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v3, x3a, aa); ab_sum = fma(v3, x3b, ab_sum);
            half2 v4 = as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v4, x4a, aa); ab_sum = fma(v4, x4b, ab_sum);
            half2 v5 = as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v5, x5a, aa); ab_sum = fma(v5, x5b, ab_sum);
            half2 v6 = as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v6, x6a, aa); ab_sum = fma(v6, x6b, ab_sum);
            half2 v7 = as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v7, x7a, aa); ab_sum = fma(v7, x7b, ab_sum);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab_sum.x + ab_sum.y) * sc0[r]);
        }
    }

    for (int r = 0; r < 4; r++) {
        float ta = simd_sum(s0a[r]);
        float tb = simd_sum(s0b[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = ta;
            dst[N + first_row + (uint)r] = tb;
        }
    }
}

kernel void gdn_conv_silu_t2(
    device const float  * qkv_in   [[buffer(0)]], // [2 * conv_dim]
    device const float4 * conv_w   [[buffer(1)]], // [conv_dim]
    device       float4 * cs_cur   [[buffer(2)]], // active state -> receives final (m=1)
    device       float4 * cs_mid   [[buffer(3)]], // alt state -> receives mid (m=0)
    device       float  * conv_out [[buffer(4)]], // [2 * conv_dim]
    constant     uint   & conv_dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= conv_dim) return;
    float4 w = conv_w[gid];
    float4 s = cs_cur[gid];

    float x0 = qkv_in[gid];
    float acc0 = dot(float4(s.x, s.y, s.z, x0), w);
    conv_out[gid] = silu_f32(acc0);
    float4 s_mid = float4(s.y, s.z, x0, 0.0f);
    cs_mid[gid] = s_mid;

    float x1 = qkv_in[conv_dim + gid];
    float acc1 = dot(float4(s_mid.x, s_mid.y, s_mid.z, x1), w);
    conv_out[conv_dim + gid] = silu_f32(acc1);
    cs_cur[gid] = float4(s_mid.y, s_mid.z, x1, 0.0f);
}

kernel void gdn_recurrence_t2(
    device const float * qkv_conv [[buffer(0)]], // [2 * 10240]
    device const float * alpha    [[buffer(1)]], // [2 * 48]
    device const float * beta     [[buffer(2)]], // [2 * 48]
    device const float * ssm_a    [[buffer(3)]], // [48]
    device const float * dt_bias  [[buffer(4)]], // [48]
    device       half  * s_cur    [[buffer(5)]], // active [48 * 128 * 128] -> receives final
    device       half  * s_mid    [[buffer(6)]], // alt [48 * 128 * 128] -> receives mid
    device       float * dst      [[buffer(7)]], // [2 * 6144]
    constant     uint  & conv_dim [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint h   = tgpig.y;
    const uint hk  = h % N_KH;
    const uint i20 = tgpig.x * 4u + sgitg;
    if (i20 >= 128u) return;

    const uint64_t row_off = ((uint64_t)h * 128u + i20) * 128u;
    device half * sc_ptr = s_cur + row_off;
    device half * sm_ptr = s_mid + row_off;

    float s0 = float(sc_ptr[tiisg +  0u]);
    float s1 = float(sc_ptr[tiisg + 32u]);
    float s2 = float(sc_ptr[tiisg + 64u]);
    float s3 = float(sc_ptr[tiisg + 96u]);

    const float a_w  = ssm_a[h];
    const float bias = dt_bias[h];
    const float scale = 1.0f / sqrt(128.0f);

    for (uint m = 0u; m < 2u; m++) {
        device const float * base_qkv = qkv_conv + (uint64_t)m * conv_dim;
        device const float * q_ptr = base_qkv + hk * 128u;
        device const float * k_ptr = base_qkv + GDN_KOFF + hk * 128u;
        device const float * v_ptr = base_qkv + GDN_VOFF + h * 128u;

        const float x_a = alpha[m * N_VH + h] + bias;
        const float sp  = (x_a > 20.0f) ? x_a : log(1.0f + exp(x_a));
        const float g_exp = exp(a_w * sp);
        const float b_sig = 1.0f / (1.0f + exp(-beta[m * N_VH + h]));

        s0 *= g_exp; s1 *= g_exp; s2 *= g_exp; s3 *= g_exp;
        const float k0 = k_ptr[tiisg +  0u];
        const float k1 = k_ptr[tiisg + 32u];
        const float k2 = k_ptr[tiisg + 64u];
        const float k3 = k_ptr[tiisg + 96u];

        float sk = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float d  = (v_ptr[i20] - sk) * b_sig;

        s0 += k0 * d; s1 += k1 * d; s2 += k2 * d; s3 += k3 * d;

        float y = simd_sum(
            s0 * q_ptr[tiisg +  0u] +
            s1 * q_ptr[tiisg + 32u] +
            s2 * q_ptr[tiisg + 64u] +
            s3 * q_ptr[tiisg + 96u]
        ) * scale;

        half h0 = (half)s0, h1 = (half)s1, h2 = (half)s2, h3 = (half)s3;
        s0 = float(h0); s1 = float(h1); s2 = float(h2); s3 = float(h3);

        if (tiisg == 0) {
            dst[(uint64_t)m * D_INNER + h * 128u + i20] = y;
        }
        device half * dst_s = (m == 0u) ? sm_ptr : sc_ptr;
        dst_s[tiisg +  0u] = h0;
        dst_s[tiisg + 32u] = h1;
        dst_s[tiisg + 64u] = h2;
        dst_s[tiisg + 96u] = h3;
    }
}

// ===========================================================================
// 13. MTP Draft Head (blk.64, Coalesced Q4_0-SoA) Kernels
// ===========================================================================
kernel void mtp_prep_h_batch(
    device       float * pending_h   [[buffer(0)]], // [5120]
    device const float * xnorm_batch [[buffer(1)]], // [M * 5120]
    device       float * h_out       [[buffer(2)]], // [M * 5120]
    constant     uint  & M           [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N_EMBD) return;
    float prev = pending_h[gid];
    float last = xnorm_batch[(uint64_t)(M - 1u) * N_EMBD + gid];
    pending_h[gid] = last;
    h_out[gid] = prev;
    for (uint m = 1u; m < M; m++) {
        h_out[(uint64_t)m * N_EMBD + gid] = xnorm_batch[(uint64_t)(m - 1u) * N_EMBD + gid];
    }
}

kernel void mtp_concat_rmsnorm(
    device const float * e_in       [[buffer(0)]], // [M * 5120]
    device const float * h_in       [[buffer(1)]], // [M * 5120]
    device const float * enorm_w    [[buffer(2)]], // [5120]
    device const float * hnorm_w    [[buffer(3)]], // [5120]
    device       float * concat_out [[buffer(4)]], // [M * 10240]
    constant     float & eps        [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = 0(e) or 1(h), .y = m
    uint  lid   [[thread_index_in_threadgroup]], // 0..255
    uint  tiisg [[thread_index_in_simdgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint is_h = tgpig.x;
    const uint m    = tgpig.y;
    device const float * src = (is_h == 0u ? e_in : h_in) + (uint64_t)m * N_EMBD;
    device const float * nw  = (is_h == 0u) ? enorm_w : hnorm_w;

    float ss = 0.0f;
    for (uint i = lid; i < N_EMBD; i += 256u) {
        float v = src[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; s++) tot += sh[s];
        sh[0] = rsqrt(tot / float(N_EMBD) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = sh[0];
    device float * dst = concat_out + (uint64_t)m * (2u * N_EMBD) + is_h * N_EMBD;
    for (uint i = lid; i < N_EMBD; i += 256u) {
        dst[i] = src[i] * scale * nw[i];
    }
}

kernel void silu_mul_f32(
    device const float * gate  [[buffer(0)]],
    device const float * up    [[buffer(1)]],
    device       float * dst   [[buffer(2)]],
    constant     uint  & count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = silu_f32(gate[gid]) * up[gid];
}

kernel void mul_mv_q4_0_soa(
    device const uint4 * w_qs [[buffer(0)]], // [N, K/32]
    device const half  * w_sc [[buffer(1)]], // [N, K/32]
    device const float * x_in [[buffer(2)]], // [K]
    device       float * dst  [[buffer(3)]], // [N]
    constant     uint2 & dims [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]], // N / 16
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]] // TG: (32, 4, 1) -> 4 rows/SG
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K >> 5u;
    const uint first_row = (tgpig.x * 4u + sgitg) * 4u;
    if (first_row >= N) return;

    const half2 bias4 = half2(1032.0h);
    float4 sumf = float4(0.0f);
    for (uint ib = tiisg; ib < nb; ib += 32u) {
        device const float4 * xp = (device const float4 *)(x_in + (ib << 5u));
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];

        const half2 xe0 = half2(x0.x, x0.z), xo0 = half2(x0.y, x0.w);
        const half2 xe1 = half2(x1.x, x1.z), xo1 = half2(x1.y, x1.w);
        const half2 xe2 = half2(x2.x, x2.z), xo2 = half2(x2.y, x2.w);
        const half2 xe3 = half2(x3.x, x3.z), xo3 = half2(x3.y, x3.w);
        const half2 xe4 = half2(x4.x, x4.z), xo4 = half2(x4.y, x4.w);
        const half2 xe5 = half2(x5.x, x5.z), xo5 = half2(x5.y, x5.w);
        const half2 xe6 = half2(x6.x, x6.z), xo6 = half2(x6.y, x6.w);
        const half2 xe7 = half2(x7.x, x7.z), xo7 = half2(x7.y, x7.w);

        for (int r = 0; r < 4; r++) {
            const uint64_t blk_idx = (uint64_t)(first_row + (uint)r) * nb + ib;
            const uint4 wq = w_qs[blk_idx];
            const half d = w_sc[blk_idx];

            half2 acc = half2(0.0h);
            acc = fma(as_type<half2>(( wq.x        & 0x000F000Fu) | 0x64006400u) - bias4, xe0, acc);
            acc = fma(as_type<half2>(((wq.x >>  8) & 0x000F000Fu) | 0x64006400u) - bias4, xo0, acc);
            acc = fma(as_type<half2>(((wq.x >>  4) & 0x000F000Fu) | 0x64006400u) - bias4, xe4, acc);
            acc = fma(as_type<half2>(((wq.x >> 12) & 0x000F000Fu) | 0x64006400u) - bias4, xo4, acc);

            acc = fma(as_type<half2>(( wq.y        & 0x000F000Fu) | 0x64006400u) - bias4, xe1, acc);
            acc = fma(as_type<half2>(((wq.y >>  8) & 0x000F000Fu) | 0x64006400u) - bias4, xo1, acc);
            acc = fma(as_type<half2>(((wq.y >>  4) & 0x000F000Fu) | 0x64006400u) - bias4, xe5, acc);
            acc = fma(as_type<half2>(((wq.y >> 12) & 0x000F000Fu) | 0x64006400u) - bias4, xo5, acc);

            acc = fma(as_type<half2>(( wq.z        & 0x000F000Fu) | 0x64006400u) - bias4, xe2, acc);
            acc = fma(as_type<half2>(((wq.z >>  8) & 0x000F000Fu) | 0x64006400u) - bias4, xo2, acc);
            acc = fma(as_type<half2>(((wq.z >>  4) & 0x000F000Fu) | 0x64006400u) - bias4, xe6, acc);
            acc = fma(as_type<half2>(((wq.z >> 12) & 0x000F000Fu) | 0x64006400u) - bias4, xo6, acc);

            acc = fma(as_type<half2>(( wq.w        & 0x000F000Fu) | 0x64006400u) - bias4, xe3, acc);
            acc = fma(as_type<half2>(((wq.w >>  8) & 0x000F000Fu) | 0x64006400u) - bias4, xo3, acc);
            acc = fma(as_type<half2>(((wq.w >>  4) & 0x000F000Fu) | 0x64006400u) - bias4, xe7, acc);
            acc = fma(as_type<half2>(((wq.w >> 12) & 0x000F000Fu) | 0x64006400u) - bias4, xo7, acc);

            sumf[r] += float((acc.x + acc.y) * d);
        }
    }

    for (int r = 0; r < 4; r++) {
        float t = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) dst[first_row + (uint)r] = t;
    }
}

kernel void mul_mv_q4_0_soa_t2(
    device const uint4 * w_qs [[buffer(0)]],
    device const half  * w_sc [[buffer(1)]],
    device const float * x_in [[buffer(2)]], // [2 * K]
    device       float * dst  [[buffer(3)]], // [2 * N]
    constant     uint2 & dims [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K >> 5u;
    const uint first_row = (tgpig.x * 4u + sgitg) * 4u;
    if (first_row >= N) return;

    const half2 bias4 = half2(1032.0h);
    float4 sa = float4(0.0f);
    float4 sb = float4(0.0f);
    for (uint ib = tiisg; ib < nb; ib += 32u) {
        device const float4 * xpa = (device const float4 *)(x_in + (ib << 5u));
        device const float4 * xpb = (device const float4 *)(x_in + K + (ib << 5u));
        const float4 xa0 = xpa[0], xa1 = xpa[1], xa2 = xpa[2], xa3 = xpa[3];
        const float4 xa4 = xpa[4], xa5 = xpa[5], xa6 = xpa[6], xa7 = xpa[7];
        const float4 xb0 = xpb[0], xb1 = xpb[1], xb2 = xpb[2], xb3 = xpb[3];
        const float4 xb4 = xpb[4], xb5 = xpb[5], xb6 = xpb[6], xb7 = xpb[7];

        for (int r = 0; r < 4; r++) {
            const uint64_t blk_idx = (uint64_t)(first_row + (uint)r) * nb + ib;
            const uint4 wq = w_qs[blk_idx];
            const half d = w_sc[blk_idx];

            half2 aa = half2(0.0h), ab = half2(0.0h);
            {
                half2 v0 = as_type<half2>(( wq.x        & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v1 = as_type<half2>(((wq.x >>  8) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v2 = as_type<half2>(((wq.x >>  4) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v3 = as_type<half2>(((wq.x >> 12) & 0x000F000Fu) | 0x64006400u) - bias4;
                aa = fma(v0, half2(xa0.x, xa0.z), aa); ab = fma(v0, half2(xb0.x, xb0.z), ab);
                aa = fma(v1, half2(xa0.y, xa0.w), aa); ab = fma(v1, half2(xb0.y, xb0.w), ab);
                aa = fma(v2, half2(xa4.x, xa4.z), aa); ab = fma(v2, half2(xb4.x, xb4.z), ab);
                aa = fma(v3, half2(xa4.y, xa4.w), aa); ab = fma(v3, half2(xb4.y, xb4.w), ab);
            }
            {
                half2 v0 = as_type<half2>(( wq.y        & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v1 = as_type<half2>(((wq.y >>  8) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v2 = as_type<half2>(((wq.y >>  4) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v3 = as_type<half2>(((wq.y >> 12) & 0x000F000Fu) | 0x64006400u) - bias4;
                aa = fma(v0, half2(xa1.x, xa1.z), aa); ab = fma(v0, half2(xb1.x, xb1.z), ab);
                aa = fma(v1, half2(xa1.y, xa1.w), aa); ab = fma(v1, half2(xb1.y, xb1.w), ab);
                aa = fma(v2, half2(xa5.x, xa5.z), aa); ab = fma(v2, half2(xb5.x, xb5.z), ab);
                aa = fma(v3, half2(xa5.y, xa5.w), aa); ab = fma(v3, half2(xb5.y, xb5.w), ab);
            }
            {
                half2 v0 = as_type<half2>(( wq.z        & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v1 = as_type<half2>(((wq.z >>  8) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v2 = as_type<half2>(((wq.z >>  4) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v3 = as_type<half2>(((wq.z >> 12) & 0x000F000Fu) | 0x64006400u) - bias4;
                aa = fma(v0, half2(xa2.x, xa2.z), aa); ab = fma(v0, half2(xb2.x, xb2.z), ab);
                aa = fma(v1, half2(xa2.y, xa2.w), aa); ab = fma(v1, half2(xb2.y, xb2.w), ab);
                aa = fma(v2, half2(xa6.x, xa6.z), aa); ab = fma(v2, half2(xb6.x, xb6.z), ab);
                aa = fma(v3, half2(xa6.y, xa6.w), aa); ab = fma(v3, half2(xb6.y, xb6.w), ab);
            }
            {
                half2 v0 = as_type<half2>(( wq.w        & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v1 = as_type<half2>(((wq.w >>  8) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v2 = as_type<half2>(((wq.w >>  4) & 0x000F000Fu) | 0x64006400u) - bias4;
                half2 v3 = as_type<half2>(((wq.w >> 12) & 0x000F000Fu) | 0x64006400u) - bias4;
                aa = fma(v0, half2(xa3.x, xa3.z), aa); ab = fma(v0, half2(xb3.x, xb3.z), ab);
                aa = fma(v1, half2(xa3.y, xa3.w), aa); ab = fma(v1, half2(xb3.y, xb3.w), ab);
                aa = fma(v2, half2(xa7.x, xa7.z), aa); ab = fma(v2, half2(xb7.x, xb7.z), ab);
                aa = fma(v3, half2(xa7.y, xa7.w), aa); ab = fma(v3, half2(xb7.y, xb7.w), ab);
            }

            sa[r] += float((aa.x + aa.y) * d);
            sb[r] += float((ab.x + ab.y) * d);
        }
    }

    for (int r = 0; r < 4; r++) {
        float ta = simd_sum(sa[r]);
        float tb = simd_sum(sb[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = ta;
            dst[N + first_row + (uint)r] = tb;
        }
    }
}

kernel void mul_mm_q4_0_soa_simd64(
    device const uint4 * w_qs  [[buffer(0)]],
    device const half  * w_sc  [[buffer(1)]],
    device const float * x_mat [[buffer(2)]], // [M * K]
    device       float * dst   [[buffer(3)]], // [M * N]
    constant     uint3 & dims  [[buffer(4)]], // K, N, M
    uint3  tgpig [[threadgroup_position_in_grid]], // (N/64, (M+63)/64, 1)
    uint   lid   [[thread_index_in_threadgroup]],  // TG: (32, 4, 1) -> 128 threads
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint nb = K >> 5u;
    const uint n_start = tgpig.x * 64u;
    const uint m_start = tgpig.y * 64u;
    if (n_start >= N || m_start >= M) return;

    const uint sg_m = sgitg >> 1u;
    const uint sg_n = sgitg & 1u;

    threadgroup uint sh_raw[4096]; // >= 64*40*2 + 64*40*2 = 10240 bytes; sc = 8192 bytes
    threadgroup half * sa = (threadgroup half *)sh_raw;
    threadgroup half * sb = sa + 2560u;

    simdgroup_float8x8 acc[4][4];
    for (uint im = 0u; im < 4u; im++)
        for (uint in = 0u; in < 4u; in++)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint row_w = lid & 63u;
    const uint sub   = lid >> 6u; // 0 or 1
    const uint b_k4  = (lid & 7u) * 4u;
    const uint b_m0  = lid >> 3u;

    for (uint ib = 0u; ib < nb; ib++) {
        if (n_start + row_w < N) {
            const uint64_t blk_idx = (uint64_t)(n_start + row_w) * nb + ib;
            const uint4 q4 = w_qs[blk_idx];
            const half  d  = w_sc[blk_idx];
            const uint w0 = (sub == 0u) ? q4.x : q4.z;
            const uint w1 = (sub == 0u) ? q4.y : q4.w;
            const uchar4 b0 = as_type<uchar4>(w0);
            const uchar4 b1 = as_type<uchar4>(w1);
            const uint c0 = sub * 8u;
            *(threadgroup half4 *)(sa + row_w * 40u + c0 +  0u) = (half4(b0 & 0x0Fu) - 8.0h) * d;
            *(threadgroup half4 *)(sa + row_w * 40u + c0 +  4u) = (half4(b1 & 0x0Fu) - 8.0h) * d;
            *(threadgroup half4 *)(sa + row_w * 40u + c0 + 16u) = (half4(b0 >> 4u)   - 8.0h) * d;
            *(threadgroup half4 *)(sa + row_w * 40u + c0 + 20u) = (half4(b1 >> 4u)   - 8.0h) * d;
        } else {
            const uint c0 = sub * 8u;
            *(threadgroup half4 *)(sa + row_w * 40u + c0 +  0u) = half4(0.0h);
            *(threadgroup half4 *)(sa + row_w * 40u + c0 +  4u) = half4(0.0h);
            *(threadgroup half4 *)(sa + row_w * 40u + c0 + 16u) = half4(0.0h);
            *(threadgroup half4 *)(sa + row_w * 40u + c0 + 20u) = half4(0.0h);
        }

        const uint k_base = (ib << 5u) + b_k4;
        for (uint pass = 0u; pass < 4u; pass++) {
            uint mr = b_m0 + pass * 16u;
            if (m_start + mr < M) {
                float4 xv = *(device const float4 *)(x_mat + (uint64_t)(m_start + mr) * K + k_base);
                *(threadgroup half4 *)(sb + mr * 40u + b_k4) = half4(xv);
            } else {
                *(threadgroup half4 *)(sb + mr * 40u + b_k4) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (uint im = 0u; im < 4u; im++) simdgroup_load(ma[im], sb + (sg_m * 32u + im * 8u) * 40u + ks, 40u);
            for (uint in = 0u; in < 4u; in++) simdgroup_load(mb[in], sa + (sg_n * 32u + in * 8u) * 40u + ks, 40u, ulong2(0, 0), true);
            for (uint im = 0u; im < 4u; im++)
                for (uint in = 0u; in < 4u; in++)
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * sc_buf = (threadgroup float *)sh_raw;
    for (uint m_half = 0u; m_half < 2u; m_half++) {
        if (sg_m == m_half) {
            for (uint im = 0u; im < 4u; im++)
                for (uint in = 0u; in < 4u; in++)
                    simdgroup_store(acc[im][in], sc_buf + (im * 8u) * 64u + (sg_n * 32u + in * 8u), 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < 2048u; i += 128u) {
            uint rm = i >> 6u;
            uint cn = i & 63u;
            uint gm = m_start + m_half * 32u + rm;
            if (gm < M && n_start + cn < N) dst[(uint64_t)gm * N + n_start + cn] = sc_buf[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_gqa_split_kv_t2(
    device const float * q_in      [[buffer(0)]], // [2 * 6144]
    device const half  * k_cache   [[buffer(1)]], // [max_ctx * 4 * 256]
    device const half  * v_cache   [[buffer(2)]], // [max_ctx * 4 * 256]
    device       float * part_buf  [[buffer(3)]], // [2 * 24 * P * 258]
    constant     uint2 & params    [[buffer(4)]], // .x = pos (seq0=pos+1, seq1=pos+2), .y = P_splits
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint pos = params.x;
    const uint seq0 = pos + 1u;
    const uint seq1 = pos + 2u;
    const uint P = params.y;
    const uint hkv = tgpig.x;
    const uint sp = tgpig.y;
    const uint hq = hkv * GQA + (uint)sgitg;
    const float kq_scale = 1.0f / 16.0f;

    const uint d_base = (uint)tiisg * 8u;
    device const float4 * qp0 = (device const float4 *)(q_in + hq * 256u + d_base);
    device const float4 * qp1 = (device const float4 *)(q_in + Q_DIM + hq * 256u + d_base);
    float4 q0a = qp0[0], q0b = qp0[1];
    float4 q1a = qp1[0], q1b = qp1[1];

    float m0 = -INFINITY, l0 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float m1 = -INFINITY, l1 = 0.0f;
    float4 o1a = float4(0.0f), o1b = float4(0.0f);

    const uint split_stride = (seq1 + P - 1u) / P;
    const uint t_start = sp * split_stride;
    const uint t_end = min(seq1, t_start + split_stride);

    threadgroup uint4 kv_sh[2][KV_ROWS][32];
    const uint row = (uint)sgitg % KV_ROWS;
    const uint is_v = (uint)sgitg / KV_ROWS;

    for (uint t = t_start; t < t_end; t += KV_ROWS) {
        const uint load_t = t + row;
        if (load_t < t_end) {
            const uint64_t kv_off = ((uint64_t)load_t * N_HEAD_KV + hkv) * 256u + (uint64_t)d_base;
            kv_sh[is_v][row][tiisg] = (is_v == 0u)
                ? *(device const uint4 *)(k_cache + kv_off)
                : *(device const uint4 *)(v_cache + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nb = min(KV_ROWS, t_end - t);
        for (uint b = 0u; b < nb; b++) {
            const uint cur_t = t + b;
            uint4 ku = kv_sh[0][b][tiisg];
            float4 k0 = float4(as_type<half4>(ku.xy));
            float4 k1 = float4(as_type<half4>(ku.zw));
            float dot1 = simd_sum(dot(q1a, k0) + dot(q1b, k1)) * kq_scale;
            float dot0 = (cur_t < seq0) ? (simd_sum(dot(q0a, k0) + dot(q0b, k1)) * kq_scale) : 0.0f;

            uint4 vu = kv_sh[1][b][tiisg];
            float4 v0 = float4(as_type<half4>(vu.xy));
            float4 v1 = float4(as_type<half4>(vu.zw));

            float m1_new = max(m1, dot1);
            float alpha1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - m1_new);
            float p1 = exp(dot1 - m1_new);
            l1 = l1 * alpha1 + p1;
            m1 = m1_new;
            o1a = o1a * alpha1 + p1 * v0;
            o1b = o1b * alpha1 + p1 * v1;

            if (cur_t < seq0) {
                float m0_new = max(m0, dot0);
                float alpha0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - m0_new);
                float p0 = exp(dot0 - m0_new);
                l0 = l0 * alpha0 + p0;
                m0 = m0_new;
                o0a = o0a * alpha0 + p0 * v0;
                o0b = o0b * alpha0 + p0 * v1;
            }
        }
        if (t + KV_ROWS < t_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint tok_stride = N_HEAD * P * 258u;
    const uint ml_off = N_HEAD * P * 256u;
    const uint slot = hq * P + sp;
    device float * p0_buf = part_buf;
    device float * p1_buf = part_buf + tok_stride;
    if (tiisg == 0) {
        p0_buf[ml_off + slot] = m0;
        p0_buf[ml_off + N_HEAD * P + slot] = l0;
        p1_buf[ml_off + slot] = m1;
        p1_buf[ml_off + N_HEAD * P + slot] = l1;
    }
    device float4 * po0 = (device float4 *)(p0_buf + slot * 256u + d_base);
    po0[0] = o0a;
    po0[1] = o0b;
    device float4 * po1 = (device float4 *)(p1_buf + slot * 256u + d_base);
    po1[0] = o1a;
    po1[1] = o1b;
}

kernel void attn_gqa_split_merge_t2(
    device const float * part_buf [[buffer(0)]],
    device const float * gate_in  [[buffer(1)]], // [2 * 6144]
    device       float * dst      [[buffer(2)]], // [2 * 6144]
    constant     uint  & P        [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // .x = h (0..23), .y = m (0..1)
    uint  lid   [[thread_index_in_threadgroup]]
) {
    const uint h = tgpig.x;
    const uint m = tgpig.y;
    device const float * pb = part_buf + (uint64_t)m * (N_HEAD * P * 258u);
    const uint ml_off = N_HEAD * P * 256u;
    threadgroup float sh_m[32];
    threadgroup float sh_l[32];
    if (lid < P) {
        uint slot = h * P + lid;
        sh_m[lid] = pb[ml_off + slot];
        sh_l[lid] = pb[ml_off + N_HEAD * P + slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = -INFINITY;
    for (uint s = 0u; s < P; s++) gmax = max(gmax, sh_m[s]);
    float gsum = 0.0f;
    float gval = 0.0f;
    for (uint s = 0u; s < P; s++) {
        if (sh_l[s] > 0.0f) {
            float w = exp(sh_m[s] - gmax);
            gsum += sh_l[s] * w;
            gval += pb[(h * P + s) * 256u + lid] * w;
        }
    }
    float out_v = (gsum > 0.0f) ? (gval / gsum) : 0.0f;
    const uint64_t out_off = (uint64_t)m * Q_DIM + h * 256u + lid;
    float gate_s = 1.0f / (1.0f + exp(-gate_in[out_off]));
    dst[out_off] = out_v * gate_s;
}

// ===========================================================================
// 14. Multi-Token MTP Verify Kernels (T=3 & T=4 PQ2 FP16-act + Generic Rollback)
// ===========================================================================
kernel void mul_mv_t3_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]], // [3 * K / 8] uint4s (FP16)
    device       float * dst  [[buffer(3)]], // [3 * N]
    constant     uint2 & dims [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]], // N / 8
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]] // TG: (32, 4, 1) -> 2 rows/SG
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float2 s0a = 0, s0b = 0, s0c = 0;
    const half2 bias = half2(1025.0h);
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1], uc0 = xuc[0], uc1 = xuc[1];
        half2 x0a = as_type<half2>(ua0.x), x1a = as_type<half2>(ua0.y), x2a = as_type<half2>(ua0.z), x3a = as_type<half2>(ua0.w);
        half2 x4a = as_type<half2>(ua1.x), x5a = as_type<half2>(ua1.y), x6a = as_type<half2>(ua1.z), x7a = as_type<half2>(ua1.w);
        half2 x0b = as_type<half2>(ub0.x), x1b = as_type<half2>(ub0.y), x2b = as_type<half2>(ub0.z), x3b = as_type<half2>(ub0.w);
        half2 x4b = as_type<half2>(ub1.x), x5b = as_type<half2>(ub1.y), x6b = as_type<half2>(ub1.z), x7b = as_type<half2>(ub1.w);
        half2 x0c = as_type<half2>(uc0.x), x1c = as_type<half2>(uc0.y), x2c = as_type<half2>(uc0.z), x3c = as_type<half2>(uc0.w);
        half2 x4c = as_type<half2>(uc1.x), x5c = as_type<half2>(uc1.y), x6c = as_type<half2>(uc1.z), x7c = as_type<half2>(uc1.w);
        uint2 wa = t_qs2[(ib * 8u + it) * 4u + sgitg];
        half2 sc0 = t_sc2[ib * 4u + sgitg];
        for (int r = 0; r < 2; r++) {
            uint w = wa[r];
            half2 aa = 0, ab_s = 0, ac = 0;
            half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, x0a, aa); ab_s = fma(v0, x0b, ab_s); ac = fma(v0, x0c, ac);
            half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, x1a, aa); ab_s = fma(v1, x1b, ab_s); ac = fma(v1, x1c, ac);
            half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, x2a, aa); ab_s = fma(v2, x2b, ab_s); ac = fma(v2, x2c, ac);
            half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, x3a, aa); ab_s = fma(v3, x3b, ab_s); ac = fma(v3, x3c, ac);
            half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, x4a, aa); ab_s = fma(v4, x4b, ab_s); ac = fma(v4, x4c, ac);
            half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, x5a, aa); ab_s = fma(v5, x5b, ab_s); ac = fma(v5, x5c, ac);
            half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, x6a, aa); ab_s = fma(v6, x6b, ab_s); ac = fma(v6, x6c, ac);
            half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, x7a, aa); ab_s = fma(v7, x7b, ab_s); ac = fma(v7, x7c, ac);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab_s.x + ab_s.y) * sc0[r]);
            s0c[r] += float((ac.x + ac.y) * sc0[r]);
        }
    }
    for (int r = 0; r < 2; r++) {
        float ta = simd_sum(s0a[r]), tb = simd_sum(s0b[r]), tc = simd_sum(s0c[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = ta;
            dst[N + first_row + (uint)r] = tb;
            dst[2u * N + first_row + (uint)r] = tc;
        }
    }
}

kernel void mul_mv_t4_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]], // [4 * K / 8] uint4s (FP16)
    device       float * dst  [[buffer(3)]], // [4 * N]
    constant     uint2 & dims [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float2 s0a = 0, s0b = 0, s0c = 0, s0d = 0;
    const half2 bias = half2(1025.0h);
    // Prefetch the next block's weights and scales while this block computes.
    uint2 wn = ix < nb ? t_qs2[(ix * 8u + it) * 4u + sgitg] : uint2(0);
    half2 scn = ix < nb ? t_sc2[ix * 4u + sgitg] : half2(0);
    for (uint ib = ix; ib < nb; ib += 4u) {
        uint2 wa = wn; half2 sc0 = scn;
        if (ib + 4u < nb) { wn = t_qs2[((ib + 4u) * 8u + it) * 4u + sgitg]; scn = t_sc2[(ib + 4u) * 4u + sgitg]; }
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        for (int r = 0; r < 2; r++) {
            uint w = wa[r];
            half2 aa = 0, ab_s = 0, ac = 0, ad = 0;
            half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, as_type<half2>(ua0.x), aa); ab_s = fma(v0, as_type<half2>(ub0.x), ab_s); ac = fma(v0, as_type<half2>(uc0.x), ac); ad = fma(v0, as_type<half2>(ud0.x), ad);
            half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, as_type<half2>(ua0.y), aa); ab_s = fma(v1, as_type<half2>(ub0.y), ab_s); ac = fma(v1, as_type<half2>(uc0.y), ac); ad = fma(v1, as_type<half2>(ud0.y), ad);
            half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, as_type<half2>(ua0.z), aa); ab_s = fma(v2, as_type<half2>(ub0.z), ab_s); ac = fma(v2, as_type<half2>(uc0.z), ac); ad = fma(v2, as_type<half2>(ud0.z), ad);
            half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, as_type<half2>(ua0.w), aa); ab_s = fma(v3, as_type<half2>(ub0.w), ab_s); ac = fma(v3, as_type<half2>(uc0.w), ac); ad = fma(v3, as_type<half2>(ud0.w), ad);
            half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, as_type<half2>(ua1.x), aa); ab_s = fma(v4, as_type<half2>(ub1.x), ab_s); ac = fma(v4, as_type<half2>(uc1.x), ac); ad = fma(v4, as_type<half2>(ud1.x), ad);
            half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, as_type<half2>(ua1.y), aa); ab_s = fma(v5, as_type<half2>(ub1.y), ab_s); ac = fma(v5, as_type<half2>(uc1.y), ac); ad = fma(v5, as_type<half2>(ud1.y), ad);
            half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, as_type<half2>(ua1.z), aa); ab_s = fma(v6, as_type<half2>(ub1.z), ab_s); ac = fma(v6, as_type<half2>(uc1.z), ac); ad = fma(v6, as_type<half2>(ud1.z), ad);
            half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, as_type<half2>(ua1.w), aa); ab_s = fma(v7, as_type<half2>(ub1.w), ab_s); ac = fma(v7, as_type<half2>(uc1.w), ac); ad = fma(v7, as_type<half2>(ud1.w), ad);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab_s.x + ab_s.y) * sc0[r]);
            s0c[r] += float((ac.x + ac.y) * sc0[r]);
            s0d[r] += float((ad.x + ad.y) * sc0[r]);
        }
    }
    for (int r = 0; r < 2; r++) {
        float ta = simd_sum(s0a[r]), tb = simd_sum(s0b[r]), tc = simd_sum(s0c[r]), td = simd_sum(s0d[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = ta;
            dst[N + first_row + (uint)r] = tb;
            dst[2u * N + first_row + (uint)r] = tc;
            dst[3u * N + first_row + (uint)r] = td;
        }
    }
}

kernel void mul_mv_t5_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]], // [5 * K / 8] uint4s (FP16)
    device       float * dst  [[buffer(3)]], // [5 * N]
    constant     uint2 & dims [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float2 s0a = 0, s0b = 0, s0c = 0, s0d = 0, s0e = 0;
    const half2 bias = half2(1025.0h);
    // Prefetch the next block's weights and scales while this block computes.
    uint2 wn = ix < nb ? t_qs2[(ix * 8u + it) * 4u + sgitg] : uint2(0);
    half2 scn = ix < nb ? t_sc2[ix * 4u + sgitg] : half2(0);
    for (uint ib = ix; ib < nb; ib += 4u) {
        uint2 wa = wn; half2 sc0 = scn;
        if (ib + 4u < nb) { wn = t_qs2[((ib + 4u) * 8u + it) * 4u + sgitg]; scn = t_sc2[(ib + 4u) * 4u + sgitg]; }
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        device const uint4 * xue = xud + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        uint4 ue0 = xue[0], ue1 = xue[1];
        for (int r = 0; r < 2; r++) {
            uint w = wa[r];
            half2 aa = 0, ab_s = 0, ac = 0, ad = 0, ae = 0;
            half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, as_type<half2>(ua0.x), aa); ab_s = fma(v0, as_type<half2>(ub0.x), ab_s); ac = fma(v0, as_type<half2>(uc0.x), ac); ad = fma(v0, as_type<half2>(ud0.x), ad); ae = fma(v0, as_type<half2>(ue0.x), ae);
            half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, as_type<half2>(ua0.y), aa); ab_s = fma(v1, as_type<half2>(ub0.y), ab_s); ac = fma(v1, as_type<half2>(uc0.y), ac); ad = fma(v1, as_type<half2>(ud0.y), ad); ae = fma(v1, as_type<half2>(ue0.y), ae);
            half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, as_type<half2>(ua0.z), aa); ab_s = fma(v2, as_type<half2>(ub0.z), ab_s); ac = fma(v2, as_type<half2>(uc0.z), ac); ad = fma(v2, as_type<half2>(ud0.z), ad); ae = fma(v2, as_type<half2>(ue0.z), ae);
            half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, as_type<half2>(ua0.w), aa); ab_s = fma(v3, as_type<half2>(ub0.w), ab_s); ac = fma(v3, as_type<half2>(uc0.w), ac); ad = fma(v3, as_type<half2>(ud0.w), ad); ae = fma(v3, as_type<half2>(ue0.w), ae);
            half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, as_type<half2>(ua1.x), aa); ab_s = fma(v4, as_type<half2>(ub1.x), ab_s); ac = fma(v4, as_type<half2>(uc1.x), ac); ad = fma(v4, as_type<half2>(ud1.x), ad); ae = fma(v4, as_type<half2>(ue1.x), ae);
            half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, as_type<half2>(ua1.y), aa); ab_s = fma(v5, as_type<half2>(ub1.y), ab_s); ac = fma(v5, as_type<half2>(uc1.y), ac); ad = fma(v5, as_type<half2>(ud1.y), ad); ae = fma(v5, as_type<half2>(ue1.y), ae);
            half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, as_type<half2>(ua1.z), aa); ab_s = fma(v6, as_type<half2>(ub1.z), ab_s); ac = fma(v6, as_type<half2>(uc1.z), ac); ad = fma(v6, as_type<half2>(ud1.z), ad); ae = fma(v6, as_type<half2>(ue1.z), ae);
            half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, as_type<half2>(ua1.w), aa); ab_s = fma(v7, as_type<half2>(ub1.w), ab_s); ac = fma(v7, as_type<half2>(uc1.w), ac); ad = fma(v7, as_type<half2>(ud1.w), ad); ae = fma(v7, as_type<half2>(ue1.w), ae);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab_s.x + ab_s.y) * sc0[r]);
            s0c[r] += float((ac.x + ac.y) * sc0[r]);
            s0d[r] += float((ad.x + ad.y) * sc0[r]);
            s0e[r] += float((ae.x + ae.y) * sc0[r]);
        }
    }
    for (int r = 0; r < 2; r++) {
        float ta = simd_sum(s0a[r]), tb = simd_sum(s0b[r]), tc = simd_sum(s0c[r]), td = simd_sum(s0d[r]), te = simd_sum(s0e[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = ta;
            dst[N + first_row + (uint)r] = tb;
            dst[2u * N + first_row + (uint)r] = tc;
            dst[3u * N + first_row + (uint)r] = td;
            dst[4u * N + first_row + (uint)r] = te;
        }
    }
}

// One 32-bit weight word (16 K-elements) against 4 activation rows; same decode and order as t4.
static inline void t4r_row(uint w,
                           uint4 ua0, uint4 ua1, uint4 ub0, uint4 ub1,
                           uint4 uc0, uint4 uc1, uint4 ud0, uint4 ud1,
                           thread half2 &aa, thread half2 &ab, thread half2 &ac, thread half2 &ad) {
    aa = 0; ab = 0; ac = 0; ad = 0;
    half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, as_type<half2>(ua0.x), aa); ab = fma(v0, as_type<half2>(ub0.x), ab); ac = fma(v0, as_type<half2>(uc0.x), ac); ad = fma(v0, as_type<half2>(ud0.x), ad);
    half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, as_type<half2>(ua0.y), aa); ab = fma(v1, as_type<half2>(ub0.y), ab); ac = fma(v1, as_type<half2>(uc0.y), ac); ad = fma(v1, as_type<half2>(ud0.y), ad);
    half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, as_type<half2>(ua0.z), aa); ab = fma(v2, as_type<half2>(ub0.z), ab); ac = fma(v2, as_type<half2>(uc0.z), ac); ad = fma(v2, as_type<half2>(ud0.z), ad);
    half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, as_type<half2>(ua0.w), aa); ab = fma(v3, as_type<half2>(ub0.w), ab); ac = fma(v3, as_type<half2>(uc0.w), ac); ad = fma(v3, as_type<half2>(ud0.w), ad);
    half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, as_type<half2>(ua1.x), aa); ab = fma(v4, as_type<half2>(ub1.x), ab); ac = fma(v4, as_type<half2>(uc1.x), ac); ad = fma(v4, as_type<half2>(ud1.x), ad);
    half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, as_type<half2>(ua1.y), aa); ab = fma(v5, as_type<half2>(ub1.y), ab); ac = fma(v5, as_type<half2>(uc1.y), ac); ad = fma(v5, as_type<half2>(ud1.y), ad);
    half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, as_type<half2>(ua1.z), aa); ab = fma(v6, as_type<half2>(ub1.z), ab); ac = fma(v6, as_type<half2>(uc1.z), ac); ad = fma(v6, as_type<half2>(ud1.z), ad);
    half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, as_type<half2>(ua1.w), aa); ab = fma(v7, as_type<half2>(ub1.w), ab); ac = fma(v7, as_type<half2>(uc1.w), ac); ad = fma(v7, as_type<half2>(ud1.w), ad);
}

// 4 token rows, one simdgroup owns the whole 8-row tile (x loads reused across 8 rows).
// Launch 32 x 1 threads per threadgroup, grid (N+7)/8. Bit-identical to mul_mv_t4_pq2_vt8_f16.
kernel void mul_mv_t4r8_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]],
    device       float * dst  [[buffer(3)]],
    constant     uint2 & dims [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint4 * t_qs4 = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float s[8][4];
    for (int r = 0; r < 8; r++) for (int t = 0; t < 4; t++) s[r][t] = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        uint4 wq0 = t_qs4[(ib * 8u + it) * 2u + 0u];
        uint4 wq1 = t_qs4[(ib * 8u + it) * 2u + 1u];
        for (int r = 0; r < 8; r++) {
            uint w = r < 4 ? wq0[r & 3] : wq1[r & 3];
            half2 sc = t_sc2[ib * 4u + (uint)(r >> 1)];
            half2 aa, ab, ac, ad;
            t4r_row(w, ua0, ua1, ub0, ub1, uc0, uc1, ud0, ud1, aa, ab, ac, ad);
            half sr = sc[r & 1];
            s[r][0] += float((aa.x + aa.y) * sr);
            s[r][1] += float((ab.x + ab.y) * sr);
            s[r][2] += float((ac.x + ac.y) * sr);
            s[r][3] += float((ad.x + ad.y) * sr);
        }
    }
    for (int r = 0; r < 8; r++) {
        for (int t = 0; t < 4; t++) {
            float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && first_row + (uint)r < N) dst[(uint)t * N + first_row + (uint)r] = tot;
        }
    }
}

// 3 token rows, one simdgroup owns the whole 8-row tile. Same decode/accumulation order as t3.
// Launch 32 x 1 threads per threadgroup, grid (N+7)/8.
kernel void mul_mv_t3r8_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]],
    device       float * dst  [[buffer(3)]],
    constant     uint2 & dims [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint4 * t_qs4 = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float s[8][3];
    for (int r = 0; r < 8; r++) for (int t = 0; t < 3; t++) s[r][t] = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1], uc0 = xuc[0], uc1 = xuc[1];
        uint4 wq0 = t_qs4[(ib * 8u + it) * 2u + 0u];
        uint4 wq1 = t_qs4[(ib * 8u + it) * 2u + 1u];
        for (int r = 0; r < 8; r++) {
            uint w = r < 4 ? wq0[r & 3] : wq1[r & 3];
            half2 sc = t_sc2[ib * 4u + (uint)(r >> 1)];
            half2 aa = 0, ab = 0, ac = 0;
            half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, as_type<half2>(ua0.x), aa); ab = fma(v0, as_type<half2>(ub0.x), ab); ac = fma(v0, as_type<half2>(uc0.x), ac);
            half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, as_type<half2>(ua0.y), aa); ab = fma(v1, as_type<half2>(ub0.y), ab); ac = fma(v1, as_type<half2>(uc0.y), ac);
            half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, as_type<half2>(ua0.z), aa); ab = fma(v2, as_type<half2>(ub0.z), ab); ac = fma(v2, as_type<half2>(uc0.z), ac);
            half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, as_type<half2>(ua0.w), aa); ab = fma(v3, as_type<half2>(ub0.w), ab); ac = fma(v3, as_type<half2>(uc0.w), ac);
            half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, as_type<half2>(ua1.x), aa); ab = fma(v4, as_type<half2>(ub1.x), ab); ac = fma(v4, as_type<half2>(uc1.x), ac);
            half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, as_type<half2>(ua1.y), aa); ab = fma(v5, as_type<half2>(ub1.y), ab); ac = fma(v5, as_type<half2>(uc1.y), ac);
            half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, as_type<half2>(ua1.z), aa); ab = fma(v6, as_type<half2>(ub1.z), ab); ac = fma(v6, as_type<half2>(uc1.z), ac);
            half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, as_type<half2>(ua1.w), aa); ab = fma(v7, as_type<half2>(ub1.w), ab); ac = fma(v7, as_type<half2>(uc1.w), ac);
            half sr = sc[r & 1];
            s[r][0] += float((aa.x + aa.y) * sr);
            s[r][1] += float((ab.x + ab.y) * sr);
            s[r][2] += float((ac.x + ac.y) * sr);
        }
    }
    for (int r = 0; r < 8; r++) {
        for (int t = 0; t < 3; t++) {
            float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && first_row + (uint)r < N) dst[(uint)t * N + first_row + (uint)r] = tot;
        }
    }
}

// 2 token rows, one simdgroup owns the whole 8-row tile. Same math/order as t2 (x layout identical to t3).
kernel void mul_mv_t2r8_pq2_vt8_f16(
    device const uint4 * w_qs [[buffer(0)]],
    device const half2 * w_sc [[buffer(1)]],
    device const uint4 * x_u4 [[buffer(2)]],
    device       float * dst  [[buffer(3)]],
    constant     uint2 & dims [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]]
) {
    const uint K = dims.x, N = dims.y, nb = K / 128u, K8 = K >> 3u;
    const uint sg_idx = tgpig.x;
    const uint first_row = sg_idx * 8u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint4 * t_qs4 = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float s[8][2];
    for (int r = 0; r < 8; r++) for (int t = 0; t < 2; t++) s[r][t] = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 wq0 = t_qs4[(ib * 8u + it) * 2u + 0u];
        uint4 wq1 = t_qs4[(ib * 8u + it) * 2u + 1u];
        for (int r = 0; r < 8; r++) {
            uint w = r < 4 ? wq0[r & 3] : wq1[r & 3];
            half2 sc = t_sc2[ib * 4u + (uint)(r >> 1)];
            half2 aa = 0, ab = 0;
            half2 v0 = (as_type<half2>((w & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v0, as_type<half2>(ua0.x), aa); ab = fma(v0, as_type<half2>(ub0.x), ab);
            half2 v1 = (as_type<half2>((w & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v1, as_type<half2>(ua0.y), aa); ab = fma(v1, as_type<half2>(ub0.y), ab);
            half2 v2 = (as_type<half2>((w & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v2, as_type<half2>(ua0.z), aa); ab = fma(v2, as_type<half2>(ub0.z), ab);
            half2 v3 = (as_type<half2>((w & 0x00C000C0u) | 0x4C004C00u) - as_type<half2>(0x4C404C40u)); aa = fma(v3, as_type<half2>(ua0.w), aa); ab = fma(v3, as_type<half2>(ub0.w), ab);
            half2 v4 = (as_type<half2>((w & 0x03000300u) | 0x44004400u) - as_type<half2>(0x45004500u)); aa = fma(v4, as_type<half2>(ua1.x), aa); ab = fma(v4, as_type<half2>(ub1.x), ab);
            half2 v5 = (as_type<half2>(((w >> 10u) & 0x00030003u) | 0x64006400u) - as_type<half2>(0x64016401u)); aa = fma(v5, as_type<half2>(ua1.y), aa); ab = fma(v5, as_type<half2>(ub1.y), ab);
            half2 v6 = (as_type<half2>(((w >> 10u) & 0x000C000Cu) | 0x5C005C00u) - as_type<half2>(0x5C045C04u)); aa = fma(v6, as_type<half2>(ua1.z), aa); ab = fma(v6, as_type<half2>(ub1.z), ab);
            half2 v7 = (as_type<half2>(((w >> 10u) & 0x00300030u) | 0x54005400u) - as_type<half2>(0x54105410u)); aa = fma(v7, as_type<half2>(ua1.w), aa); ab = fma(v7, as_type<half2>(ub1.w), ab);
            half sr = sc[r & 1];
            s[r][0] += float((aa.x + aa.y) * sr);
            s[r][1] += float((ab.x + ab.y) * sr);
        }
    }
    for (int r = 0; r < 8; r++) {
        for (int t = 0; t < 2; t++) {
            float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && first_row + (uint)r < N) dst[(uint)t * N + first_row + (uint)r] = tot;
        }
    }
}

kernel void gdn_conv_silu_tN(
    device const float  * qkv_in   [[buffer(0)]],
    device const float4 * conv_w   [[buffer(1)]],
    device       float4 * cs_cur   [[buffer(2)]],
    device       float4 * cs_s0    [[buffer(3)]],
    device       float4 * cs_s1    [[buffer(4)]],
    device       float4 * cs_s2    [[buffer(5)]],
    device       float  * conv_out [[buffer(6)]],
    constant     uint2  & params   [[buffer(7)]], // .x = conv_dim, .y = N_tok (2..5)
    device       float4 * cs_s3    [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint conv_dim = params.x;
    const uint N_tok = params.y;
    if (gid >= conv_dim) return;
    float4 w = conv_w[gid];
    float4 s = cs_cur[gid];
    for (uint m = 0u; m < N_tok; m++) {
        float x = qkv_in[(uint64_t)m * conv_dim + gid];
        float acc = dot(float4(s.x, s.y, s.z, x), w);
        conv_out[(uint64_t)m * conv_dim + gid] = silu_f32(acc);
        s = float4(s.y, s.z, x, 0.0f);
        if (m + 1u == N_tok) cs_cur[gid] = s;
        else if (m == 0u) cs_s0[gid] = s;
        else if (m == 1u) cs_s1[gid] = s;
        else if (m == 2u) cs_s2[gid] = s;
        else cs_s3[gid] = s;
    }
}

kernel void gdn_recurrence_tN(
    device const float * qkv_conv [[buffer(0)]],
    device const float * alpha    [[buffer(1)]],
    device const float * beta     [[buffer(2)]],
    device const float * ssm_a    [[buffer(3)]],
    device const float * dt_bias  [[buffer(4)]],
    device       half  * s_cur    [[buffer(5)]],
    device       half  * s_s0     [[buffer(6)]],
    device       half  * s_s1     [[buffer(7)]],
    device       half  * s_s2     [[buffer(8)]],
    device       float * dst      [[buffer(9)]],
    constant     uint2 & params   [[buffer(10)]], // .x = conv_dim, .y = N_tok (2..5)
    device       half  * s_s3     [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint conv_dim = params.x;
    const uint N_tok = params.y;
    const uint h   = tgpig.y;
    const uint hk  = h % N_KH;
    const uint i20 = tgpig.x * 4u + sgitg;
    if (i20 >= 128u) return;

    const uint64_t row_off = ((uint64_t)h * 128u + i20) * 128u;
    device half * sc_ptr = s_cur + row_off;

    float s0 = float(sc_ptr[tiisg +  0u]);
    float s1 = float(sc_ptr[tiisg + 32u]);
    float s2 = float(sc_ptr[tiisg + 64u]);
    float s3 = float(sc_ptr[tiisg + 96u]);

    const float a_w  = ssm_a[h];
    const float bias = dt_bias[h];
    const float scale = 1.0f / sqrt(128.0f);

    for (uint m = 0u; m < N_tok; m++) {
        device const float * base_qkv = qkv_conv + (uint64_t)m * conv_dim;
        device const float * q_ptr = base_qkv + hk * 128u;
        device const float * k_ptr = base_qkv + GDN_KOFF + hk * 128u;
        device const float * v_ptr = base_qkv + GDN_VOFF + h * 128u;

        const float x_a = alpha[m * N_VH + h] + bias;
        const float sp  = (x_a > 20.0f) ? x_a : log(1.0f + exp(x_a));
        const float g_exp = exp(a_w * sp);
        const float b_sig = 1.0f / (1.0f + exp(-beta[m * N_VH + h]));

        s0 *= g_exp; s1 *= g_exp; s2 *= g_exp; s3 *= g_exp;
        const float k0 = k_ptr[tiisg +  0u];
        const float k1 = k_ptr[tiisg + 32u];
        const float k2 = k_ptr[tiisg + 64u];
        const float k3 = k_ptr[tiisg + 96u];

        float sk = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float d  = (v_ptr[i20] - sk) * b_sig;

        s0 += k0 * d; s1 += k1 * d; s2 += k2 * d; s3 += k3 * d;

        float y = simd_sum(
            s0 * q_ptr[tiisg +  0u] +
            s1 * q_ptr[tiisg + 32u] +
            s2 * q_ptr[tiisg + 64u] +
            s3 * q_ptr[tiisg + 96u]
        ) * scale;

        half h0 = (half)s0, h1 = (half)s1, h2 = (half)s2, h3 = (half)s3;
        s0 = float(h0); s1 = float(h1); s2 = float(h2); s3 = float(h3);

        if (tiisg == 0) {
            dst[(uint64_t)m * D_INNER + h * 128u + i20] = y;
        }
        device half * dst_s = ((m + 1u == N_tok) ? s_cur : (m == 0u ? s_s0 : (m == 1u ? s_s1 : (m == 2u ? s_s2 : s_s3)))) + row_off;
        dst_s[tiisg +  0u] = h0;
        dst_s[tiisg + 32u] = h1;
        dst_s[tiisg + 64u] = h2;
        dst_s[tiisg + 96u] = h3;
    }
}

template <uint StaticRows>
inline void attn_gqa_split_kv_rows(
    device const float *q_in,
    device const half *k_cache,
    device const half *v_cache,
    device float *part_buf,
    constant uint3 &params,
    uint3 tgpig,
    ushort tiisg,
    ushort sgitg,
    threadgroup uint4 *kv_sh
) {
    const uint pos = params.x;
    const uint P = params.y;
    constexpr uint capacity = StaticRows == 0u ? 4u : StaticRows;
    const uint N_all = StaticRows == 0u ? params.z : StaticRows;
    // dynamic variant: grid z picks a group of up to 4 token rows (supports up to 8+ rows)
    const uint tok_base = StaticRows == 0u ? tgpig.z * capacity : 0u;
    const uint N_tok = min(capacity, N_all - tok_base);
    const uint seq_max = pos + N_all;
    const uint hkv = tgpig.x;
    const uint sp = tgpig.y;
    const uint hq = hkv * GQA + (uint)sgitg;
    const float kq_scale = 1.0f / 16.0f;

    const uint d_base = (uint)tiisg * 8u;
    float4 qa[capacity], qb[capacity];
    float4 oa[capacity], ob[capacity];
    float  ms[capacity], ls[capacity];
    #pragma unroll
    for (uint m = 0u; m < N_tok; m++) {
        device const float4 * qp = (device const float4 *)(q_in + (uint64_t)(tok_base + m) * Q_DIM + hq * 256u + d_base);
        qa[m] = qp[0]; qb[m] = qp[1];
        oa[m] = float4(0.0f); ob[m] = float4(0.0f);
        ms[m] = -INFINITY; ls[m] = 0.0f;
    }

    const uint split_stride = (seq_max + P - 1u) / P;
    const uint t_start = sp * split_stride;
    const uint t_end = min(seq_max, t_start + split_stride);

    const uint row = (uint)sgitg % KV_ROWS;
    const uint is_v = (uint)sgitg / KV_ROWS;

    for (uint t = t_start; t < t_end; t += KV_ROWS) {
        const uint load_t = t + row;
        if (load_t < t_end) {
            const uint64_t kv_off = ((uint64_t)load_t * N_HEAD_KV + hkv) * 256u + (uint64_t)d_base;
            kv_sh[(is_v * KV_ROWS + row) * 32u + tiisg] = (is_v == 0u)
                ? *(device const uint4 *)(k_cache + kv_off)
                : *(device const uint4 *)(v_cache + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nb = min(KV_ROWS, t_end - t);
        for (uint b = 0u; b < nb; b++) {
            const uint cur_t = t + b;
            uint4 ku = kv_sh[b * 32u + tiisg];
            float4 k0 = float4(as_type<half4>(ku.xy));
            float4 k1 = float4(as_type<half4>(ku.zw));
            uint4 vu = kv_sh[(KV_ROWS + b) * 32u + tiisg];
            float4 v0 = float4(as_type<half4>(vu.xy));
            float4 v1 = float4(as_type<half4>(vu.zw));

            #pragma unroll
    for (uint m = 0u; m < N_tok; m++) {
                float dp = simd_sum(dot(qa[m], k0) + dot(qb[m], k1)) * kq_scale;
                if (cur_t <= pos + tok_base + m) {
                    float m_new = max(ms[m], dp);
                    float alpha = (ms[m] == -INFINITY) ? 0.0f : exp(ms[m] - m_new);
                    float p_val = exp(dp - m_new);
                    ls[m] = ls[m] * alpha + p_val;
                    ms[m] = m_new;
                    oa[m] = oa[m] * alpha + p_val * v0;
                    ob[m] = ob[m] * alpha + p_val * v1;
                }
            }
        }
        if (t + KV_ROWS < t_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint tok_stride = N_HEAD * P * 258u;
    const uint ml_off = N_HEAD * P * 256u;
    const uint slot = hq * P + sp;
    #pragma unroll
    for (uint m = 0u; m < N_tok; m++) {
        device float * pm = part_buf + (uint64_t)(tok_base + m) * tok_stride;
        if (tiisg == 0) {
            pm[ml_off + slot] = ms[m];
            pm[ml_off + N_HEAD * P + slot] = ls[m];
        }
        device float4 * po = (device float4 *)(pm + slot * 256u + d_base);
        po[0] = oa[m];
        po[1] = ob[m];
    }
}

kernel void attn_gqa_split_kv_tN(
    device const float * q_in      [[buffer(0)]], // [N_tok * 6144]
    device const half  * k_cache   [[buffer(1)]],
    device const half  * v_cache   [[buffer(2)]],
    device       float * part_buf  [[buffer(3)]], // [N_tok * 24 * P * 258]
    constant     uint3 & params    [[buffer(4)]], // .x = pos, .y = P_splits, .z = N_tok (2..4)
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 kv_sh[2 * KV_ROWS * 32];
    attn_gqa_split_kv_rows<0>(q_in, k_cache, v_cache, part_buf, params, tgpig, tiisg, sgitg, kv_sh);
}

kernel void attn_gqa_split_kv_t3(
    device const float * q_in      [[buffer(0)]], // [N_tok * 6144]
    device const half  * k_cache   [[buffer(1)]],
    device const half  * v_cache   [[buffer(2)]],
    device       float * part_buf  [[buffer(3)]], // [N_tok * 24 * P * 258]
    constant     uint3 & params    [[buffer(4)]], // .x = pos, .y = P_splits, .z = N_tok (2..4)
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 kv_sh[2 * KV_ROWS * 32];
    attn_gqa_split_kv_rows<3>(q_in, k_cache, v_cache, part_buf, params, tgpig, tiisg, sgitg, kv_sh);
}

kernel void attn_gqa_split_kv_t4(
    device const float * q_in      [[buffer(0)]],
    device const half  * k_cache   [[buffer(1)]],
    device const half  * v_cache   [[buffer(2)]],
    device       float * part_buf  [[buffer(3)]],
    constant     uint3 & params    [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 kv_sh[2 * KV_ROWS * 32];
    attn_gqa_split_kv_rows<4>(q_in, k_cache, v_cache, part_buf, params, tgpig, tiisg, sgitg, kv_sh);
}

kernel void attn_gqa_split_kv_t5(
    device const float * q_in      [[buffer(0)]],
    device const half  * k_cache   [[buffer(1)]],
    device const half  * v_cache   [[buffer(2)]],
    device       float * part_buf  [[buffer(3)]],
    constant     uint3 & params    [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 kv_sh[2 * KV_ROWS * 32];
    attn_gqa_split_kv_rows<5>(q_in, k_cache, v_cache, part_buf, params, tgpig, tiisg, sgitg, kv_sh);
}
// Production LUT matmul (ternary PQ2-vt8, M=5..8, float x[M][K] input). Self-contained: assumes <metal_stdlib> + `using namespace metal;` already in scope.
// Bindings: 0 qs (uint32 PQ2-vt8), 1 scales (half [(N/8)][K/128][8]), 2 float x[M][K], 3 float dst[M][N], 4 uint4 {K,N,M,Mpad=8}
// Dispatch: threads/TG (256,1,1); grid TGs = N/1024 (g16_n4) or N/256 (g8_n1). N%1024==0 / N%256==0, K%128==0 (K%64 for g16).

// LUT ternary matmul reading PQ2-vt8 weights directly. Group = the 4 weights held in one byte of a vt8 word.
// V=0: 256-entry tables indexed by raw byte. V=1: 81-entry base-3 tables (index computed from byte).
// L=0: [g][e][c], L=1: [g][c][e]; entry = half4 (4 rows). GPT groups per K tile (multiple of 4 = GPT/4 words).
// Thread lid owns n = tg*256*NPT + lid + 256*j (8 adjacent threads = one vt8 tile, adjacent words).

template <uint MC, uint TS, uint L>
inline uint lut_vt8p_idx(uint g, uint e, uint c) {
    return L == 0 ? ((g * TS + e) * MC + c) : ((g * MC + c) * TS + e);
}

template <uint MP, uint GPT, uint NPT, uint L, uint V, uint XF = 0>
kernel void lut_vt8p_kernel(
    device const uint  * w_pk   [[buffer(0)]],
    device const half  * w_sc   [[buffer(1)]],
    device const void  * x_raw  [[buffer(2)]], // XF=0: half x_t[K][Mpad]; XF=1: float x[M][K]
    device       float * dst    [[buffer(3)]],
    constant     uint4 & dims   [[buffer(4)]], // K, N, M, Mpad
    uint  tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
    constexpr uint MC = MP / 4u;
    constexpr uint WPT = GPT / 4u;
    constexpr uint KT = 4u * GPT;
    constexpr uint TS = V == 0 ? 256u : 81u;
    constexpr uint NTAB = GPT * 41u * MC;
    threadgroup half4 xs[KT * MC];
    threadgroup half4 tab[GPT * TS * MC];

    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint nb = K >> 7;
    const uint nbase = tg * (256u * NPT) + lid;

    float4 acc[NPT][MC];
    float4 part[NPT][MC];
    for (uint j = 0; j < NPT; j++)
        for (uint c = 0; c < MC; c++) { acc[j][c] = float4(0.0f); part[j][c] = float4(0.0f); }

    const uint ntiles = K / KT;
    for (uint t = 0; t < ntiles; t++) {
        const uint k0 = t * KT;
        if (XF == 0) {
            device const half4 * x_t = (device const half4 *)x_raw;
            for (uint i = lid; i < KT * MC; i += 256u) xs[i] = x_t[k0 * MC + i];
        } else {
            device const float * xf = (device const float *)x_raw;
            for (uint i = lid; i < KT * MC; i += 256u) {
                const uint kk = i / MC, cc = i % MC;
                float4 v = float4(0.0f);
                for (uint r = 0; r < 4u; r++) { const uint m = cc * 4u + r; if (m < M) v[r] = xf[m * K + k0 + kk]; }
                xs[i] = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < NTAB; i += 256u) {
            const uint c = i % MC;
            const uint r = i / MC;
            const uint d = r % 41u;
            const uint g = r / 41u;
            const uint c0 = d % 3u, c1 = (d / 3u) % 3u, c2 = (d / 9u) % 3u, c3 = d / 27u;
            const uint xb = 16u * (g >> 2) + ((g & 1u) * 8u) + ((g >> 1) & 1u);
            float4 v = float(int(c0) - 1) * float4(xs[(xb + 0u) * MC + c])
                     + float(int(c1) - 1) * float4(xs[(xb + 2u) * MC + c])
                     + float(int(c2) - 1) * float4(xs[(xb + 4u) * MC + c])
                     + float(int(c3) - 1) * float4(xs[(xb + 6u) * MC + c]);
            uint e0, e1;
            if (V == 0) {
                e0 = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                e1 = e0 ^ (((~e0) & 0x55u) << 1);
            } else { e0 = d; e1 = 80u - d; }
            tab[lut_vt8p_idx<MC, TS, L>(g, e0, c)] = half4(v);
            tab[lut_vt8p_idx<MC, TS, L>(g, e1, c)] = half4(-v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ib = k0 >> 7;
        const uint it0 = (k0 >> 4) & 7u;
        const bool last = ((k0 + KT) & 127u) == 0u;
        for (uint j = 0; j < NPT; j++) {
            const uint n = nbase + 256u * j;
            const uint tile = n >> 3, rr = n & 7u;
            const uint base = ((tile * nb + ib) * 8u + it0) * 8u + rr;
            uint w[WPT];
            for (uint q = 0; q < WPT; q++) w[q] = w_pk[base + q * 8u];
            for (uint g = 0; g < GPT; g++) {
                uint e = (w[g >> 2] >> ((g & 3u) * 8u)) & 0xffu;
                if (V == 1) e = (e & 3u) + 3u * ((e >> 2) & 3u) + 9u * ((e >> 4) & 3u) + 27u * (e >> 6);
                for (uint c = 0; c < MC; c++)
                    part[j][c] += float4(tab[lut_vt8p_idx<MC, TS, L>(g, e, c)]);
            }
            if (last) {
                const float sc = float(w_sc[(tile * nb + ib) * 8u + rr]);
                for (uint c = 0; c < MC; c++) { acc[j][c] += part[j][c] * sc; part[j][c] = float4(0.0f); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint j = 0; j < NPT; j++) {
        const uint n = nbase + 256u * j;
        for (uint c = 0; c < MC; c++)
            for (uint r = 0; r < 4u; r++) {
                const uint m = c * 4u + r;
                if (m < M) dst[m * N + n] = acc[j][c][r];
            }
    }
}


#define LUT_VT8P_ARGS device const uint*, device const half*, device const void*, device float*, constant uint4&, uint, uint
template [[host_name("lut_vt8_b_mp8_g16_n4_l1_xf32")]] kernel void lut_vt8p_kernel<8,16,4,1,1,1>(LUT_VT8P_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n1_l1_xf32")]] kernel void lut_vt8p_kernel<8,8,1,1,1,1>(LUT_VT8P_ARGS);

// ===========================================================================
// Refusal-direction ablation (runtime abliteration): y <- y - alpha * (y . d) * d on each
// row of a residual-stream write. d is unit-norm in the plain hidden basis. One threadgroup
// (256 threads) per row; f32 throughout.
// ===========================================================================
kernel void ablate_dir_f32(
    device       float * y     [[buffer(0)]], // [M * K]
    device const float * d     [[buffer(1)]], // [K]
    constant     float & alpha [[buffer(2)]],
    constant     uint  & K     [[buffer(3)]],
    uint  m     [[threadgroup_position_in_grid]],
    uint  lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    device float4 * y4 = (device float4 *)(y + (uint64_t)m * K);
    device const float4 * d4 = (device const float4 *)d;
    const uint n4 = K / 4u;
    float acc = 0.0f;
    for (uint i = lid; i < n4; i += 256u) acc += dot(y4[i], d4[i]);
    acc = simd_sum(acc);
    threadgroup float part[8];
    if (tiisg == 0) part[sgitg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0; s < 8u; ++s) tot += part[s];
    const float c = alpha * tot;
    for (uint i = lid; i < n4; i += 256u) y4[i] -= c * d4[i];
}

// Softmax probability of the argmax token: p = 1 / sum_i exp(l_i - l_top). Used to size verify passes.
kernel void top1_prob_stage1(
    device const float * logits [[buffer(0)]],
    device const uint  * top    [[buffer(1)]],
    device       float * part   [[buffer(2)]],
    constant     uint  & N      [[buffer(3)]],
    uint gid   [[thread_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg    [[threadgroup_position_in_grid]],
    uint grid  [[threads_per_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const float mx = logits[top[0]];
    float s = 0.0f;
    for (uint i = gid; i < N; i += grid) s += exp(logits[i] - mx);
    s = simd_sum(s);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float t = 0.0f;
        for (int k = 0; k < 8; k++) t += sh[k];
        part[tg] = t;
    }
}

kernel void top1_prob_stage2(
    device const float * part   [[buffer(0)]],
    device       float * out_p  [[buffer(1)]],
    constant     uint  & n_part [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    float s = lid < n_part ? part[lid] : 0.0f;
    s = simd_sum(s);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float t = 0.0f;
        for (int k = 0; k < 8; k++) t += sh[k];
        out_p[0] = 1.0f / t;
    }
}

// Prefill matmul, 64 token rows x 128 weight rows per threadgroup (bench/mm v_n128_k32; bit-exact vs mul_mm_pq2_vt8_f32).
template <uint NSG_N, uint BKS>
kernel void mm_pq2_v(
    device const uint4 * w_qs     [[buffer(0)]],
    device const half4 * w_scales [[buffer(1)]],
    device const float * x_mat    [[buffer(2)]],
    device       float * dst      [[buffer(3)]],
    constant     uint3 & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    uint   lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BN = 32u * NSG_N;
    constexpr uint NT = 64u * NSG_N;          // threads (2*NSG_N simdgroups)
    constexpr uint BK = 32u * BKS;
    constexpr uint STR = BK + 8u;
    threadgroup half sa[BN * STR];
    threadgroup half sb[64u * STR];

    const uint K = dims.x, N = dims.y;
    const uint nb = K / 128u;
    const uint n_start = tgpig.x * BN;
    const uint m_start = tgpig.y * 64u;

    const uint sg_m = (uint)sgitg / NSG_N;
    const uint sg_n = (uint)sgitg % NSG_N;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half2 bias = half2(1025.0h);
    const uint it_off = (tiisg >> 4u);
    const uint r8 = (tiisg & 7u);
    const uint p_start = ((tiisg >> 3u) & 1u) * 4u;
    const uint k_off_sa = it_off * 16u + p_start * 2u;
    const uint b_m0 = lid >> 3u;
    const uint b_k4 = (lid & 7u) * 4u;

    const uint my_sg0 = tgpig.x * (BN / 8u) + (uint)sgitg * 2u;
    device const uint * q_ptr0 = (device const uint *)(w_qs + ((uint64_t)my_sg0 * nb) * 16u);
    device const uint * q_ptr1 = q_ptr0 + (uint64_t)nb * 64u;
    device const half * s_ptr0 = (device const half *)(w_scales + ((uint64_t)my_sg0 * nb) * 2u);
    device const half * s_ptr1 = s_ptr0 + (uint64_t)nb * 8u;
    threadgroup half * da0 = sa + ((uint)sgitg * 16u + r8) * STR + k_off_sa;
    threadgroup half * da1 = da0 + 8u * STR;

    const uint nsteps = K / BK;
    for (uint st = 0u; st < nsteps; st++) {
        const uint k0 = st * BK;
        const uint ib = k0 / 128u;
        const uint sub0 = (k0 % 128u) / 32u;
        const half sc0 = s_ptr0[ib * 8u + r8];
        const half sc1 = s_ptr1[ib * 8u + r8];
        for (uint s = 0u; s < BKS; s++) {
            const uint it = (sub0 + s) * 2u + it_off;
            const uint w0 = q_ptr0[(ib * 8u + it) * 8u + r8] >> (p_start * 2u);
            const uint w1 = q_ptr1[(ib * 8u + it) * 8u + r8] >> (p_start * 2u);
            threadgroup half4 * a0 = (threadgroup half4 *)(da0 + s * 32u);
            threadgroup half4 * a1 = (threadgroup half4 *)(da1 + s * 32u);
            a0[0] = half4((as_type<half2>(( w0       & 0x00030003u) | 0x64006400u) - bias) * sc0,
                          (as_type<half2>(((w0 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc0);
            a0[1] = half4((as_type<half2>(((w0 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc0,
                          (as_type<half2>(((w0 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc0);
            a1[0] = half4((as_type<half2>(( w1       & 0x00030003u) | 0x64006400u) - bias) * sc1,
                          (as_type<half2>(((w1 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc1);
            a1[1] = half4((as_type<half2>(((w1 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc1,
                          (as_type<half2>(((w1 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc1);
            const uint k_base = k0 + s * 32u + b_k4;
            for (uint mr = b_m0; mr < 64u; mr += NT / 8u) {
                float4 xv = *(device const float4 *)(x_mat + (uint64_t)(m_start + mr) * K + k_base);
                *(threadgroup half4 *)(sb + mr * STR + s * 32u + b_k4) = half4(xv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], sb + (sg_m * 32u + i * 8u) * STR + ks, STR);
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], sa + (sg_n * 32u + j * 8u) * STR + ks, STR, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * 32u + i * 8u) * N + n_start + sg_n * 32u + j * 8u, N);
}

template [[host_name("mm_pq2_n128_k32")]] kernel void mm_pq2_v<4, 1>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);

// Prefill GEMM (bench/mm9 h_k64_direct, bit-exact vs mm_pq2_n128_k32, ~6% faster): half activations in device memory. XD=1: each simdgroup loads its X fragments straight
// from device memory (no X staging); XD=0: X staged through threadgroup memory as half.
// BKS = 32-wide K sub-steps per stage (weights only in TG memory when XD=1).
template <uint BKS, uint XD>
kernel void mm_pq2_h(
    device const uint4 * w_qs     [[buffer(0)]],
    device const half4 * w_scales [[buffer(1)]],
    device const half  * x_mat    [[buffer(2)]],
    device       float * dst      [[buffer(3)]],
    constant     uint3 & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    uint   lid   [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BN = 128u, BM = 64u, NT = 256u;
    constexpr uint BK = 32u * BKS, STR = BK + 8u;
    constexpr uint SA = BN * STR, SB = XD ? 0u : BM * STR;
    threadgroup half sh[SA + SB + (XD ? 8u : 0u)];
    threadgroup half * sa = sh;
    threadgroup half * sb = sh + SA;

    const uint K = dims.x, N = dims.y;
    const uint nb = K / 128u;
    const uint n_start = tgpig.x * BN;
    const uint m_start = tgpig.y * BM;
    const uint sg_m = (uint)sgitg / 4u;
    const uint sg_n = (uint)sgitg % 4u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half2 bias = half2(1025.0h);
    const uint it_off = (tiisg >> 4u);
    const uint r8 = (tiisg & 7u);
    const uint p_start = ((tiisg >> 3u) & 1u) * 4u;
    const uint k_off_sa = it_off * 16u + p_start * 2u;
    const uint b_m0 = lid >> 3u;
    const uint b_k4 = (lid & 7u) * 4u;

    const uint my_sg0 = tgpig.x * (BN / 8u) + (uint)sgitg * 2u;
    device const uint * q_ptr0 = (device const uint *)(w_qs + ((uint64_t)my_sg0 * nb) * 16u);
    device const uint * q_ptr1 = q_ptr0 + (uint64_t)nb * 64u;
    device const half * s_ptr0 = (device const half *)(w_scales + ((uint64_t)my_sg0 * nb) * 2u);
    device const half * s_ptr1 = s_ptr0 + (uint64_t)nb * 8u;
    threadgroup half * da0 = sa + ((uint)sgitg * 16u + r8) * STR + k_off_sa;
    threadgroup half * da1 = da0 + 8u * STR;
    device const half * xsg = x_mat + (uint64_t)(m_start + sg_m * 32u) * K;

    uint w0[BKS], w1[BKS]; half sc0, sc1;
    half4 xr[BKS];
#define MMH_FETCH(st_) { const uint k0_ = (st_) * BK; const uint ib_ = k0_ / 128u; const uint sub0_ = (k0_ % 128u) / 32u; \
        sc0 = s_ptr0[ib_ * 8u + r8]; sc1 = s_ptr1[ib_ * 8u + r8]; \
        for (uint s_ = 0u; s_ < BKS; s_++) { const uint it_ = (sub0_ + s_) * 2u + it_off; \
            w0[s_] = q_ptr0[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
            w1[s_] = q_ptr1[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
            if (!XD) xr[s_] = *(device const half4 *)(x_mat + (uint64_t)(m_start + b_m0) * K + k0_ + s_ * 32u + b_k4); } }
#define MMH_STORE() { for (uint s_ = 0u; s_ < BKS; s_++) { \
            threadgroup half4 * a0 = (threadgroup half4 *)(da0 + s_ * 32u); threadgroup half4 * a1 = (threadgroup half4 *)(da1 + s_ * 32u); \
            const uint u0 = w0[s_], u1 = w1[s_]; \
            a0[0] = half4((as_type<half2>(( u0       & 0x00030003u) | 0x64006400u) - bias) * sc0, (as_type<half2>(((u0 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
            a0[1] = half4((as_type<half2>(((u0 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc0, (as_type<half2>(((u0 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
            a1[0] = half4((as_type<half2>(( u1       & 0x00030003u) | 0x64006400u) - bias) * sc1, (as_type<half2>(((u1 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
            a1[1] = half4((as_type<half2>(((u1 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc1, (as_type<half2>(((u1 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
            if (!XD) *(threadgroup half4 *)(sb + b_m0 * STR + s_ * 32u + b_k4) = xr[s_]; } }

    const uint nsteps = K / BK;
    MMH_FETCH(0u);
    MMH_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0u; st < nsteps; st++) {
        const bool more = (st + 1u < nsteps);
        if (more) MMH_FETCH(st + 1u);
        const uint k0 = st * BK;
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            if (XD) { for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], xsg + (uint64_t)(i * 8u) * K + k0 + ks, K); }
            else    { for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], sb + (sg_m * 32u + i * 8u) * STR + ks, STR); }
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], sa + (sg_n * 32u + j * 8u) * STR + ks, STR, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) MMH_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef MMH_FETCH
#undef MMH_STORE
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * 32u + i * 8u) * N + n_start + sg_n * 32u + j * 8u, N);
}
template [[host_name("mm_pq2_h64")]] kernel void mm_pq2_h<2, 1>(device const uint4 *, device const half4 *, device const half *, device float *, constant uint3 &, uint3, uint, ushort, ushort);


// Flash prefill (bench/fa9 pipe_rb2, bit-exact vs attn_gqa_flash_prefill_gated_rb2, 1.15-1.2x at 4K-16K) with software pipelining. Iteration t runs QK^T of key tile t+1
// interleaved with PV of tile t (S chains are latency-bound; PV's 32 accumulators fill the gaps),
// lazy O rescale (skipped when no row max changed: alpha == 1 exactly, so bit-identical).
// TG = (kv head, 8*RB query rows), simdgroups = GQA heads x RB row blocks. TG memory: K(t+1) + V(t).
template<uint RB>
kernel void fa_pipe(
    device const float * q_in      [[buffer(0)]],
    device const float * gate_in   [[buffer(1)]],
    device const half  * k_cache   [[buffer(2)]],
    device const half  * v_cache   [[buffer(3)]],
    device       float * dst       [[buffer(4)]],
    constant     uint  & start_pos [[buffer(5)]],
    constant     uint  & M         [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half Ks[32 * 256];
    threadgroup half Vs[32 * 256];
    constexpr uint NTH = GQA * 32u * RB;
    const uint hkv = tgpig.x;
    const uint m0 = tgpig.y * (8u * RB) + ((uint)sgitg / GQA) * 8u;
    const uint h = hkv * GQA + ((uint)sgitg % GQA);
    const uint tid = (uint)sgitg * 32u + (uint)tiisg;

    const uint qid = (uint)tiisg >> 2;
    const uint fm = (qid & 4u) + (((uint)tiisg >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + ((uint)tiisg & 1u) * 2u;
    const uint mrow = m0 + fm;
    const bool row_ok = mrow < M;
    const uint limit = start_pos + (row_ok ? mrow : (M - 1u));

    simdgroup_half8x8 Qf[32];
    {
        device const float * qp = q_in + (uint64_t)(row_ok ? mrow : 0u) * Q_DIM + h * 256u + fn;
        for (uint kd = 0; kd < 32; kd++) {
            float2 v = row_ok ? *(device const float2 *)(qp + kd * 8u) : float2(0.0f);
            v *= 0.0625f;
            Qf[kd] = simdgroup_half8x8(0);
            Qf[kd].thread_elements()[0] = (half)v.x;
            Qf[kd].thread_elements()[1] = (half)v.y;
        }
    }

    simdgroup_float8x8 O[32];
    for (uint i = 0; i < 32; i++) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const uint m_hi = min(tgpig.y * (8u * RB) + 8u * RB, M) - 1u;
    const uint kmax = start_pos + m_hi + 1u;
    const uint ntiles = (kmax + 31u) / 32u;

    // stage K tile kt (and V tile vt) -- either may be skipped with ~0u
#define FP_STAGE(kt_, vt_) \
    for (uint i = tid; i < 1024u; i += NTH) { \
        uint r = i >> 5, c = (i & 31u) * 8u; \
        if ((kt_) != ~0u) { uint tt_ = (kt_) * 32u + r; uint4 kv = uint4(0); \
            if (tt_ < kmax) kv = *(device const uint4 *)(k_cache + ((uint64_t)tt_ * N_HEAD_KV + hkv) * 256u + c); \
            *(threadgroup uint4 *)(Ks + r * 256u + c) = kv; } \
        if ((vt_) != ~0u) { uint tt_ = (vt_) * 32u + r; uint4 vv = uint4(0); \
            if (tt_ < kmax) vv = *(device const uint4 *)(v_cache + ((uint64_t)tt_ * N_HEAD_KV + hkv) * 256u + c); \
            *(threadgroup uint4 *)(Vs + r * 256u + c) = vv; } }

    simdgroup_float8x8 S[4];
    simdgroup_half8x8 P[4];
    // softmax of S (tile kt_) -> P, updates m_run/l_run, lazily rescales O
#define FP_SOFTMAX(kt_) { \
        float sv[8]; float rmax = -INFINITY; \
        for (uint j = 0; j < 4; j++) for (uint e = 0; e < 2; e++) { \
            uint tt_ = (kt_) * 32u + j * 8u + fn + e; float x = S[j].thread_elements()[e]; \
            x = (tt_ <= limit) ? x : -INFINITY; sv[j * 2 + e] = x; rmax = max(rmax, x); } \
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)1)); \
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)8)); \
        float m_new = max(m_run, rmax); \
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new); \
        m_run = m_new; float psum = 0.0f; \
        for (uint j = 0; j < 4; j++) { float p0 = exp(sv[j * 2] - m_new), p1 = exp(sv[j * 2 + 1] - m_new); psum += p0 + p1; \
            P[j] = simdgroup_half8x8(0); P[j].thread_elements()[0] = (half)p0; P[j].thread_elements()[1] = (half)p1; } \
        l_run = l_run * alpha + psum; \
        if (simd_any(alpha != 1.0f)) for (uint i = 0; i < 32; i++) { O[i].thread_elements()[0] *= alpha; O[i].thread_elements()[1] *= alpha; } }

    // prologue: S(0)
    FP_STAGE(0u, ~0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 4; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kd = 0; kd < 32; kd++)
        for (uint j = 0; j < 4; j++) {
            simdgroup_half8x8 Kb;
            simdgroup_load(Kb, Ks + j * 8u * 256u + kd * 8u, 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S[j], Qf[kd], Kb, S[j]);
        }
    FP_SOFTMAX(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < ntiles; t++) {
        const bool nxt = (t + 1u < ntiles);
        FP_STAGE(nxt ? t + 1u : ~0u, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) {
            for (uint j = 0; j < 4; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kd = 0; kd < 32; kd++) {
                for (uint j = 0; j < 4; j++) {
                    simdgroup_half8x8 Kb;
                    simdgroup_load(Kb, Ks + j * 8u * 256u + kd * 8u, 256, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[j], Qf[kd], Kb, S[j]);
                }
                for (uint j = 0; j < 4; j++) {
                    simdgroup_half8x8 Vb;
                    simdgroup_load(Vb, Vs + j * 8u * 256u + kd * 8u, 256);
                    simdgroup_multiply_accumulate(O[kd], P[j], Vb, O[kd]);
                }
            }
        } else {
            for (uint dj = 0; dj < 32; dj++)
                for (uint j = 0; j < 4; j++) {
                    simdgroup_half8x8 Vb;
                    simdgroup_load(Vb, Vs + j * 8u * 256u + dj * 8u, 256);
                    simdgroup_multiply_accumulate(O[dj], P[j], Vb, O[dj]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (nxt) FP_SOFTMAX(t + 1u);
    }
#undef FP_STAGE
#undef FP_SOFTMAX

    l_run += simd_shuffle_xor(l_run, (ushort)1);
    l_run += simd_shuffle_xor(l_run, (ushort)8);
    if (row_ok) {
        const float inv = 1.0f / l_run;
        for (uint dj = 0; dj < 32; dj++) {
            uint64_t off = (uint64_t)mrow * Q_DIM + h * 256u + dj * 8u + fn;
            float2 g = *(device const float2 *)(gate_in + off);
            float2 o = float2(O[dj].thread_elements()[0], O[dj].thread_elements()[1]) * inv;
            float2 gs = 1.0f / (1.0f + exp(-g));
            *(device float2 *)(dst + off) = o * gs;
        }
    }
}
// kernel void fa_pipe<1>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("attn_gqa_flash_prefill_pipe_rb2")]] kernel void fa_pipe<2>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
// kernel void fa_pipe<4>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);


// ---- fa_pv: 64-key tiles, K staged in TG (32 KB), V read from device; pipelined like fa_pipe.
// ---- flash prefill with software pipelining. Iteration t runs QK^T of key tile t+1
// interleaved with PV of tile t (S chains are latency-bound; PV's 32 accumulators fill the gaps),
// lazy O rescale (skipped when no row max changed: alpha == 1 exactly, so bit-identical).
// TG = (kv head, 8*RB query rows), simdgroups = GQA heads x RB row blocks. TG memory: K(t+1) + V(t).
template<uint RB, uint PIPE>
kernel void fa_pv(
    device const float * q_in      [[buffer(0)]],
    device const float * gate_in   [[buffer(1)]],
    device const half  * k_cache   [[buffer(2)]],
    device const half  * v_cache   [[buffer(3)]],
    device       float * dst       [[buffer(4)]],
    constant     uint  & start_pos [[buffer(5)]],
    constant     uint  & M         [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half Ks[64 * 256];
    constexpr uint NTH = GQA * 32u * RB;
    const uint hkv = tgpig.x;
    const uint m0 = tgpig.y * (8u * RB) + ((uint)sgitg / GQA) * 8u;
    const uint h = hkv * GQA + ((uint)sgitg % GQA);
    const uint tid = (uint)sgitg * 32u + (uint)tiisg;

    const uint qid = (uint)tiisg >> 2;
    const uint fm = (qid & 4u) + (((uint)tiisg >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + ((uint)tiisg & 1u) * 2u;
    const uint mrow = m0 + fm;
    const bool row_ok = mrow < M;
    const uint limit = start_pos + (row_ok ? mrow : (M - 1u));

    simdgroup_half8x8 Qf[32];
    {
        device const float * qp = q_in + (uint64_t)(row_ok ? mrow : 0u) * Q_DIM + h * 256u + fn;
        for (uint kd = 0; kd < 32; kd++) {
            float2 v = row_ok ? *(device const float2 *)(qp + kd * 8u) : float2(0.0f);
            v *= 0.0625f;
            Qf[kd] = simdgroup_half8x8(0);
            Qf[kd].thread_elements()[0] = (half)v.x;
            Qf[kd].thread_elements()[1] = (half)v.y;
        }
    }

    simdgroup_float8x8 O[32];
    for (uint i = 0; i < 32; i++) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const uint m_hi = min(tgpig.y * (8u * RB) + 8u * RB, M) - 1u;
    const uint kmax = start_pos + m_hi + 1u;
    const uint ntiles = (kmax + 63u) / 64u;

    // stage K tile kt (and V tile vt) -- either may be skipped with ~0u
#define FP_STAGE(kt_) \
    for (uint i = tid; i < 2048u; i += NTH) { \
        uint r = i >> 5, c = (i & 31u) * 8u; uint tt_ = (kt_) * 64u + r; uint4 kv = uint4(0); \
        if (tt_ < kmax) kv = *(device const uint4 *)(k_cache + ((uint64_t)tt_ * N_HEAD_KV + hkv) * 256u + c); \
        *(threadgroup uint4 *)(Ks + r * 256u + c) = kv; }

    simdgroup_float8x8 S[8];
    simdgroup_half8x8 P[8];
    // softmax of S (tile kt_) -> P, updates m_run/l_run, lazily rescales O
#define FP_SOFTMAX(kt_) { \
        float sv[16]; float rmax = -INFINITY; \
        for (uint j = 0; j < 8; j++) for (uint e = 0; e < 2; e++) { \
            uint tt_ = (kt_) * 64u + j * 8u + fn + e; float x = S[j].thread_elements()[e]; \
            x = (tt_ <= limit) ? x : -INFINITY; sv[j * 2 + e] = x; rmax = max(rmax, x); } \
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)1)); \
        rmax = max(rmax, simd_shuffle_xor(rmax, (ushort)8)); \
        float m_new = max(m_run, rmax); \
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new); \
        m_run = m_new; float psum = 0.0f; \
        for (uint j = 0; j < 8; j++) { float p0 = exp(sv[j * 2] - m_new), p1 = exp(sv[j * 2 + 1] - m_new); psum += p0 + p1; \
            P[j] = simdgroup_half8x8(0); P[j].thread_elements()[0] = (half)p0; P[j].thread_elements()[1] = (half)p1; } \
        l_run = l_run * alpha + psum; \
        if (simd_any(alpha != 1.0f)) for (uint i = 0; i < 32; i++) { O[i].thread_elements()[0] *= alpha; O[i].thread_elements()[1] *= alpha; } }

#define FP_S() { for (uint j = 0; j < 8; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
        for (uint kd = 0; kd < 32; kd++) for (uint j = 0; j < 8; j++) { simdgroup_half8x8 Kb; \
            simdgroup_load(Kb, Ks + j * 8u * 256u + kd * 8u, 256, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(S[j], Qf[kd], Kb, S[j]); } }
#define FP_PV(vt_) { device const half * vb_ = v_cache + ((uint64_t)(vt_) * 64u * N_HEAD_KV + hkv) * 256u; \
        for (uint dj = 0; dj < 32; dj++) for (uint j = 0; j < 8; j++) { simdgroup_half8x8 Vb; \
            simdgroup_load(Vb, vb_ + (uint64_t)j * 8u * KV_DIM + dj * 8u, KV_DIM); \
            simdgroup_multiply_accumulate(O[dj], P[j], Vb, O[dj]); } }
    if (!PIPE) {
        for (uint t = 0; t < ntiles; t++) {
            FP_STAGE(t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FP_S();
            FP_SOFTMAX(t);
            FP_PV(t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        FP_STAGE(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FP_S();
        FP_SOFTMAX(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < ntiles; t++) {
            const bool nxt = (t + 1u < ntiles);
            if (nxt) {
                FP_STAGE(t + 1u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device const half * vb_ = v_cache + ((uint64_t)t * 64u * N_HEAD_KV + hkv) * 256u;
                for (uint j = 0; j < 8; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kd = 0; kd < 32; kd++) {
                    for (uint j = 0; j < 8; j++) { simdgroup_half8x8 Kb;
                        simdgroup_load(Kb, Ks + j * 8u * 256u + kd * 8u, 256, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S[j], Qf[kd], Kb, S[j]); }
                    for (uint j = 0; j < 8; j++) { simdgroup_half8x8 Vb;
                        simdgroup_load(Vb, vb_ + (uint64_t)j * 8u * KV_DIM + kd * 8u, KV_DIM);
                        simdgroup_multiply_accumulate(O[kd], P[j], Vb, O[kd]); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                FP_SOFTMAX(t + 1u);
            } else {
                FP_PV(t);
            }
        }
    }
#undef FP_S
#undef FP_PV
#undef FP_STAGE
#undef FP_SOFTMAX

    l_run += simd_shuffle_xor(l_run, (ushort)1);
    l_run += simd_shuffle_xor(l_run, (ushort)8);
    if (row_ok) {
        const float inv = 1.0f / l_run;
        for (uint dj = 0; dj < 32; dj++) {
            uint64_t off = (uint64_t)mrow * Q_DIM + h * 256u + dj * 8u + fn;
            float2 g = *(device const float2 *)(gate_in + off);
            float2 o = float2(O[dj].thread_elements()[0], O[dj].thread_elements()[1]) * inv;
            float2 gs = 1.0f / (1.0f + exp(-g));
            *(device float2 *)(dst + off) = o * gs;
        }
    }
}
template [[host_name("attn_gqa_flash_prefill_pv64_rb2")]] kernel void fa_pv<2, 0>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);

// ---- ANE FFN co-processor layout kernels: p.x = first row, p.y = T (rows handled by the ANE).
// x16 (token-major f16 rows of N_EMBD) -> xcm (1, N_EMBD, 1, T) channel-major.
kernel void ane_pack_x(device const half * x16 [[buffer(0)]], device half * xcm [[buffer(1)]],
                       constant uint2 & p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 64u + lid, t = tg.y;
    xcm[(uint64_t)c * p.y + t] = x16[(uint64_t)(p.x + t) * N_EMBD + c];
}
// ycm (1, N_EMBD, 1, T) f16 -> proj rows [p.x, p.x + T) f32.
kernel void ane_unpack_y(device const half * ycm [[buffer(0)]], device float * proj [[buffer(1)]],
                         constant uint2 & p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 64u + lid, t = tg.y;
    proj[(uint64_t)(p.x + t) * N_EMBD + c] = float(ycm[(uint64_t)c * p.y + t]);
}
// ycm (1, c0 + c1, 1, T) f16 -> d0 rows [row0..row0+T, c0] + d1 rows [row0..row0+T, c1] f32. p = {row0, T, c0, c1}.
kernel void ane_unpack_split2(device const half * ycm [[buffer(0)]], device float * d0 [[buffer(1)]],
                              device float * d1 [[buffer(2)]], constant uint4 & p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 64u + lid, t = tg.y, row = p.x + t, T = p.y, c0 = p.z, c1 = p.w;
    float v = float(ycm[(uint64_t)c * T + t]);
    if (c < c0) d0[(uint64_t)row * c0 + c] = v;
    else d1[(uint64_t)row * c1 + (c - c0)] = v;
}
// ycm (1, c0 + 2*c1, 1, T) f16 -> d0 [c0], d1 [c1], d2 [c1] f32. p = {row0, T, c0, c1}.
kernel void ane_unpack_split3(device const half * ycm [[buffer(0)]], device float * d0 [[buffer(1)]],
                              device float * d1 [[buffer(2)]], device float * d2 [[buffer(3)]],
                              constant uint4 & p [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * 64u + lid, t = tg.y, row = p.x + t, T = p.y, c0 = p.z, c1 = p.w;
    float v = float(ycm[(uint64_t)c * T + t]);
    if (c < c0) d0[(uint64_t)row * c0 + c] = v;
    else if (c < c0 + c1) d1[(uint64_t)row * c1 + (c - c0)] = v;
    else d2[(uint64_t)row * c1 + (c - c0 - c1)] = v;
}
