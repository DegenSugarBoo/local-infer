// Prefill PQ2 matmul variants (BM = 64 token rows). Same weight layout/decoding as mul_mm_pq2_vt8.
// NSG_N: simdgroup columns (each simdgroup = 32 rows x 32 cols of output); BN = 32*NSG_N.
// BKS: 32-wide K sub-steps staged per barrier pair (BK = 32*BKS).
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

template [[host_name("v_n64_k32")]]  kernel void mm_pq2_v<2, 1>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
template [[host_name("v_n64_k64")]]  kernel void mm_pq2_v<2, 2>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
template [[host_name("v_n128_k32")]] kernel void mm_pq2_v<4, 1>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
template [[host_name("v_n128_k64")]] kernel void mm_pq2_v<4, 2>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);

// General register-blocked variant: each simdgroup computes (MT*8) x (NT*8) outputs; SGM x SGN simdgroups.
// TG covers 64 token rows (SGM*MT*8 == 64) and BN = SGN*NT*8 weight rows. BK = 32.
template <uint MT, uint NT, uint SGM, uint SGN>
kernel void mm_pq2_g(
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
    constexpr uint NSG = SGM * SGN;
    constexpr uint NTH = 32u * NSG;
    constexpr uint BN = SGN * NT * 8u;
    constexpr uint GPS = BN / 8u / NSG;      // 8-row weight groups staged per simdgroup
    constexpr uint STR = 40u;
    threadgroup half sa[BN * STR];
    threadgroup half sb[64u * STR];

    const uint K = dims.x, N = dims.y;
    const uint nb = K / 128u;
    const uint n_start = tgpig.x * BN;
    const uint m_start = tgpig.y * 64u;
    const uint sg_m = (uint)sgitg / SGN;
    const uint sg_n = (uint)sgitg % SGN;

    simdgroup_float8x8 acc[MT][NT];
    for (uint i = 0; i < MT; i++) for (uint j = 0; j < NT; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half2 bias = half2(1025.0h);
    const uint it_off = (tiisg >> 4u);
    const uint r8 = (tiisg & 7u);
    const uint p_start = ((tiisg >> 3u) & 1u) * 4u;
    const uint k_off_sa = it_off * 16u + p_start * 2u;
    const uint b_m0 = lid >> 3u;
    const uint b_k4 = (lid & 7u) * 4u;
    const uint g0 = tgpig.x * (BN / 8u) + (uint)sgitg * GPS;
    device const uint * q_base = (device const uint *)(w_qs + ((uint64_t)g0 * nb) * 16u);
    device const half * s_base = (device const half *)(w_scales + ((uint64_t)g0 * nb) * 2u);

    for (uint ib = 0u; ib < nb; ib++) {
        half sc[GPS];
        for (uint g = 0; g < GPS; g++) sc[g] = s_base[(uint64_t)g * nb * 8u + ib * 8u + r8];
        for (uint sub = 0u; sub < 4u; sub++) {
            const uint it = sub * 2u + it_off;
            for (uint g = 0; g < GPS; g++) {
                const uint w = q_base[(uint64_t)g * nb * 64u + (ib * 8u + it) * 8u + r8] >> (p_start * 2u);
                threadgroup half4 * da = (threadgroup half4 *)(sa + (((uint)sgitg * GPS + g) * 8u + r8) * STR + k_off_sa);
                da[0] = half4((as_type<half2>(( w       & 0x00030003u) | 0x64006400u) - bias) * sc[g],
                              (as_type<half2>(((w >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc[g]);
                da[1] = half4((as_type<half2>(((w >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc[g],
                              (as_type<half2>(((w >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc[g]);
            }
            const uint k_base = ib * 128u + sub * 32u + b_k4;
            for (uint mr = b_m0; mr < 64u; mr += NTH / 8u) {
                float4 xv = *(device const float4 *)(x_mat + (uint64_t)(m_start + mr) * K + k_base);
                *(threadgroup half4 *)(sb + mr * STR + b_k4) = half4(xv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 ma[MT], mb[NT];
                for (uint i = 0; i < MT; i++) simdgroup_load(ma[i], sb + (sg_m * MT * 8u + i * 8u) * STR + ks, STR);
                for (uint j = 0; j < NT; j++) simdgroup_load(mb[j], sa + (sg_n * NT * 8u + j * 8u) * STR + ks, STR, ulong2(0, 0), true);
                for (uint i = 0; i < MT; i++) for (uint j = 0; j < NT; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < NT; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * MT * 8u + i * 8u) * N + n_start + sg_n * NT * 8u + j * 8u, N);
}

#define GV(NAME, MT, NT, SGM, SGN) template [[host_name(NAME)]] kernel void mm_pq2_g<MT, NT, SGM, SGN>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
GV("g_4x8_2x2", 4, 8, 2, 2)   // sg 32x64, BN 128, 4 sg
GV("g_8x4_1x4", 8, 4, 1, 4)   // sg 64x32, BN 128, 4 sg
GV("g_8x8_1x2", 8, 8, 1, 2)   // sg 64x64, BN 128, 2 sg
GV("g_4x8_2x1", 4, 8, 2, 1)   // sg 32x64, BN 64, 2 sg
GV("g_8x4_1x2", 8, 4, 1, 2)   // sg 64x32, BN 64, 2 sg
#undef GV
