#include <metal_stdlib>
using namespace metal;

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
            half2 v0 = as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias; aa = fma(v0, x0a, aa); ab_s = fma(v0, x0b, ab_s); ac = fma(v0, x0c, ac);
            half2 v1 = as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v1, x1a, aa); ab_s = fma(v1, x1b, ab_s); ac = fma(v1, x1c, ac);
            half2 v2 = as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v2, x2a, aa); ab_s = fma(v2, x2b, ab_s); ac = fma(v2, x2c, ac);
            half2 v3 = as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v3, x3a, aa); ab_s = fma(v3, x3b, ab_s); ac = fma(v3, x3c, ac);
            half2 v4 = as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v4, x4a, aa); ab_s = fma(v4, x4b, ab_s); ac = fma(v4, x4c, ac);
            half2 v5 = as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v5, x5a, aa); ab_s = fma(v5, x5b, ab_s); ac = fma(v5, x5c, ac);
            half2 v6 = as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v6, x6a, aa); ab_s = fma(v6, x6b, ab_s); ac = fma(v6, x6c, ac);
            half2 v7 = as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v7, x7a, aa); ab_s = fma(v7, x7b, ab_s); ac = fma(v7, x7c, ac);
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
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        uint2 wa = t_qs2[(ib * 8u + it) * 4u + sgitg];
        half2 sc0 = t_sc2[ib * 4u + sgitg];
        for (int r = 0; r < 2; r++) {
            uint w = wa[r];
            half2 aa = 0, ab_s = 0, ac = 0, ad = 0;
            half2 v0 = as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias; aa = fma(v0, as_type<half2>(ua0.x), aa); ab_s = fma(v0, as_type<half2>(ub0.x), ab_s); ac = fma(v0, as_type<half2>(uc0.x), ac); ad = fma(v0, as_type<half2>(ud0.x), ad);
            half2 v1 = as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v1, as_type<half2>(ua0.y), aa); ab_s = fma(v1, as_type<half2>(ub0.y), ab_s); ac = fma(v1, as_type<half2>(uc0.y), ac); ad = fma(v1, as_type<half2>(ud0.y), ad);
            half2 v2 = as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v2, as_type<half2>(ua0.z), aa); ab_s = fma(v2, as_type<half2>(ub0.z), ab_s); ac = fma(v2, as_type<half2>(uc0.z), ac); ad = fma(v2, as_type<half2>(ud0.z), ad);
            half2 v3 = as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v3, as_type<half2>(ua0.w), aa); ab_s = fma(v3, as_type<half2>(ub0.w), ab_s); ac = fma(v3, as_type<half2>(uc0.w), ac); ad = fma(v3, as_type<half2>(ud0.w), ad);
            half2 v4 = as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v4, as_type<half2>(ua1.x), aa); ab_s = fma(v4, as_type<half2>(ub1.x), ab_s); ac = fma(v4, as_type<half2>(uc1.x), ac); ad = fma(v4, as_type<half2>(ud1.x), ad);
            half2 v5 = as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v5, as_type<half2>(ua1.y), aa); ab_s = fma(v5, as_type<half2>(ub1.y), ab_s); ac = fma(v5, as_type<half2>(uc1.y), ac); ad = fma(v5, as_type<half2>(ud1.y), ad);
            half2 v6 = as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v6, as_type<half2>(ua1.z), aa); ab_s = fma(v6, as_type<half2>(ub1.z), ab_s); ac = fma(v6, as_type<half2>(uc1.z), ac); ad = fma(v6, as_type<half2>(ud1.z), ad);
            half2 v7 = as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v7, as_type<half2>(ua1.w), aa); ab_s = fma(v7, as_type<half2>(ub1.w), ab_s); ac = fma(v7, as_type<half2>(uc1.w), ac); ad = fma(v7, as_type<half2>(ud1.w), ad);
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

