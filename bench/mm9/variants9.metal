
// ---- mmx: PQ2-vt8 prefill GEMM, BN = 128 weight rows, 8 simdgroups (decode mapping: 16 rows/SG),
// BM token rows split SGM x SGN, register prefetch of step st+1 during MMA of step st,
// DB = double-buffered threadgroup tiles (1 barrier/step) else single buffer (2 barriers/step).
template <uint BM, uint SGM, uint SGN, uint DB>
kernel void mmx(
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
    constexpr uint BN = 128u, NT = 256u, STR = 40u;
    constexpr uint TM = BM / SGM, TN = BN / SGN, IM = TM / 8u, IN = TN / 8u;
    constexpr uint SA = BN * STR, SB = BM * STR, BUF = SA + SB;
    constexpr uint XL = BM * 32u / (4u * NT);   // float4 X loads per thread per step
    threadgroup half sh[BUF * (DB ? 2u : 1u)];

    const uint K = dims.x, N = dims.y;
    const uint nb = K / 128u;
    const uint n_start = tgpig.x * BN;
    const uint m_start = tgpig.y * BM;
    const uint sg_m = (uint)sgitg / SGN;
    const uint sg_n = (uint)sgitg % SGN;

    simdgroup_float8x8 acc[IM][IN];
    for (uint i = 0; i < IM; i++) for (uint j = 0; j < IN; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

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
    const uint da_off = ((uint)sgitg * 16u + r8) * STR + k_off_sa;
    device const float * xrow = x_mat + (uint64_t)(m_start + b_m0) * K + b_k4;

    uint w0, w1; half sc0, sc1; float4 xr[XL];
#define MMX_FETCH(st_) { \
        const uint k0_ = (st_) * 32u; const uint ib_ = k0_ >> 7u; const uint it_ = ((k0_ & 127u) >> 5u) * 2u + it_off; \
        w0 = q_ptr0[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
        w1 = q_ptr1[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
        sc0 = s_ptr0[ib_ * 8u + r8]; sc1 = s_ptr1[ib_ * 8u + r8]; \
        for (uint i_ = 0; i_ < XL; i_++) xr[i_] = *(device const float4 *)(xrow + (uint64_t)i_ * (NT / 8u) * K + k0_); }
#define MMX_STORE(buf_) { \
        threadgroup half * sa_ = sh + (buf_) * BUF; threadgroup half * sb_ = sa_ + SA; \
        threadgroup half4 * a0 = (threadgroup half4 *)(sa_ + da_off); \
        threadgroup half4 * a1 = (threadgroup half4 *)(sa_ + da_off + 8u * STR); \
        a0[0] = half4((as_type<half2>(( w0       & 0x00030003u) | 0x64006400u) - bias) * sc0, \
                      (as_type<half2>(((w0 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
        a0[1] = half4((as_type<half2>(((w0 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc0, \
                      (as_type<half2>(((w0 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
        a1[0] = half4((as_type<half2>(( w1       & 0x00030003u) | 0x64006400u) - bias) * sc1, \
                      (as_type<half2>(((w1 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
        a1[1] = half4((as_type<half2>(((w1 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc1, \
                      (as_type<half2>(((w1 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
        for (uint i_ = 0; i_ < XL; i_++) *(threadgroup half4 *)(sb_ + (b_m0 + i_ * (NT / 8u)) * STR + b_k4) = half4(xr[i_]); }

    const uint nsteps = K / 32u;
    MMX_FETCH(0u);
    MMX_STORE(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0u; st < nsteps; st++) {
        const uint cur = DB ? (st & 1u) : 0u;
        const bool more = (st + 1u < nsteps);
        if (more) MMX_FETCH(st + 1u);
        threadgroup const half * sa_ = sh + cur * BUF;
        threadgroup const half * sb_ = sa_ + SA;
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ma[IM], mb[IN];
            for (uint i = 0; i < IM; i++) simdgroup_load(ma[i], sb_ + (sg_m * TM + i * 8u) * STR + ks, STR);
            for (uint j = 0; j < IN; j++) simdgroup_load(mb[j], sa_ + (sg_n * TN + j * 8u) * STR + ks, STR, ulong2(0, 0), true);
            for (uint i = 0; i < IM; i++) for (uint j = 0; j < IN; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (DB) {
            if (more) MMX_STORE(cur ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (more) MMX_STORE(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#undef MMX_FETCH
#undef MMX_STORE
    for (uint i = 0; i < IM; i++)
        for (uint j = 0; j < IN; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * TM + i * 8u) * N + n_start + sg_n * TN + j * 8u, N);
}
#define MMXV(NAME, BM, SGM, SGN, DB) template [[host_name(NAME)]] kernel void mmx<BM, SGM, SGN, DB>(device const uint4 *, device const half4 *, device const float *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
MMXV("x64_24_s", 64, 2, 4, 0)
MMXV("x64_24_d", 64, 2, 4, 1)
MMXV("x128_24_s", 128, 2, 4, 0)
MMXV("x128_42_s", 128, 4, 2, 0)
MMXV("x128_24_d", 128, 2, 4, 1)

// ---- mmh: half activations in device memory. XD=1: each simdgroup loads its X fragments straight
// from device memory (no X staging); XD=0: X staged through threadgroup memory as half.
// BKS = 32-wide K sub-steps per stage (weights only in TG memory when XD=1).
template <uint BKS, uint XD>
kernel void mmh(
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
#define MMHV(NAME, BKS, XD) template [[host_name(NAME)]] kernel void mmh<BKS, XD>(device const uint4 *, device const half4 *, device const half *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
MMHV("h_k32_stage", 1, 0)
MMHV("h_k32_direct", 1, 1)
MMHV("h_k64_direct", 2, 1)
MMHV("h_k128_direct", 4, 1)

// ---- mmp: per-simdgroup private weight decode (no threadgroup-wide barriers). Each simdgroup decodes
// the 32 weight rows it consumes (4 row-groups) into its own TG slice, double-buffered;
// X (half) read straight from device memory. SG grid 2 (M) x 4 (N) as before: rows decoded twice.
template <uint BKS, uint DBF, uint PAD>
kernel void mmp(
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
    constexpr uint BN = 128u, BM = 64u;
    constexpr uint BK = 32u * BKS, STR = BK + PAD;
    constexpr uint SLICE = 32u * STR;
    threadgroup half sh[8u * (DBF ? 2u : 1u) * SLICE];

    const uint K = dims.x, N = dims.y;
    const uint nb = K / 128u;
    const uint n_start = tgpig.x * BN;
    const uint m_start = tgpig.y * BM;
    const uint sg_m = (uint)sgitg / 4u;
    const uint sg_n = (uint)sgitg % 4u;
    threadgroup half * my = sh + (uint)sgitg * (DBF ? 2u : 1u) * SLICE;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half2 bias = half2(1025.0h);
    const uint it_off = (tiisg >> 4u);
    const uint r8 = (tiisg & 7u);
    const uint p_start = ((tiisg >> 3u) & 1u) * 4u;
    const uint k_off_sa = it_off * 16u + p_start * 2u;

    // this SG's 4 row-groups: n_start/8 + sg_n*4 + g
    const uint rg0 = tgpig.x * (BN / 8u) + sg_n * 4u;
    device const uint * q_ptr = (device const uint *)(w_qs + ((uint64_t)rg0 * nb) * 16u);   // + g * nb*64
    device const half * s_ptr = (device const half *)(w_scales + ((uint64_t)rg0 * nb) * 2u); // + g * nb*8
    device const half * xsg = x_mat + (uint64_t)(m_start + sg_m * 32u) * K;

    uint w[4][BKS]; half sc[4];
#define MMP_FETCH(st_) { const uint k0_ = (st_) * BK; const uint ib_ = k0_ / 128u; const uint sub0_ = (k0_ % 128u) / 32u; \
        for (uint g = 0; g < 4u; g++) { sc[g] = s_ptr[(uint64_t)g * nb * 8u + ib_ * 8u + r8]; \
            for (uint s_ = 0u; s_ < BKS; s_++) { const uint it_ = (sub0_ + s_) * 2u + it_off; \
                w[g][s_] = q_ptr[(uint64_t)g * nb * 64u + (ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); } } }
#define MMP_STORE(buf_) { threadgroup half * base_ = my + (buf_) * SLICE + r8 * STR + k_off_sa; \
        for (uint g = 0; g < 4u; g++) for (uint s_ = 0u; s_ < BKS; s_++) { \
            threadgroup half4 * a = (threadgroup half4 *)(base_ + g * 8u * STR + s_ * 32u); const uint u = w[g][s_]; const half c = sc[g]; \
            a[0] = half4((as_type<half2>(( u       & 0x00030003u) | 0x64006400u) - bias) * c, (as_type<half2>(((u >> 2) & 0x00030003u) | 0x64006400u) - bias) * c); \
            a[1] = half4((as_type<half2>(((u >> 4) & 0x00030003u) | 0x64006400u) - bias) * c, (as_type<half2>(((u >> 6) & 0x00030003u) | 0x64006400u) - bias) * c); } }

    const uint nsteps = K / BK;
    MMP_FETCH(0u);
    MMP_STORE(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0u; st < nsteps; st++) {
        const uint cur = DBF ? (st & 1u) : 0u;
        const bool more = (st + 1u < nsteps);
        if (more) MMP_FETCH(st + 1u);
        const uint k0 = st * BK;
        threadgroup const half * sa = my + cur * SLICE;
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], xsg + (uint64_t)(i * 8u) * K + k0 + ks, K);
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], sa + (j * 8u) * STR + ks, STR, ulong2(0, 0), true);
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (DBF) { if (more) MMP_STORE(cur ^ 1u); simdgroup_barrier(mem_flags::mem_threadgroup); }
        else { simdgroup_barrier(mem_flags::mem_threadgroup); if (more) MMP_STORE(0u); simdgroup_barrier(mem_flags::mem_threadgroup); }
    }
#undef MMP_FETCH
#undef MMP_STORE
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * 32u + i * 8u) * N + n_start + sg_n * 32u + j * 8u, N);
}
#define MMPV(NAME, BKS, DBF, PAD) template [[host_name(NAME)]] kernel void mmp<BKS, DBF, PAD>(device const uint4 *, device const half4 *, device const half *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
MMPV("hp_k32_s8", 1, 0, 8)
MMPV("hp_k32_d0", 1, 1, 0)
MMPV("hp_k32_d4", 1, 1, 4)
MMPV("hp_k64_s8", 2, 0, 8)

// ---- mmt: mmh with C^T = W * X^T (weights untransposed from TG, X transposed from device). half activations in device memory. XD=1: each simdgroup loads its X fragments straight
// from device memory (no X staging); XD=0: X staged through threadgroup memory as half.
// BKS = 32-wide K sub-steps per stage (weights only in TG memory when XD=1).
template <uint BKS, uint XD>
kernel void mmt(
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
#define MMT_FETCH(st_) { const uint k0_ = (st_) * BK; const uint ib_ = k0_ / 128u; const uint sub0_ = (k0_ % 128u) / 32u; \
        sc0 = s_ptr0[ib_ * 8u + r8]; sc1 = s_ptr1[ib_ * 8u + r8]; \
        for (uint s_ = 0u; s_ < BKS; s_++) { const uint it_ = (sub0_ + s_) * 2u + it_off; \
            w0[s_] = q_ptr0[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
            w1[s_] = q_ptr1[(ib_ * 8u + it_) * 8u + r8] >> (p_start * 2u); \
            if (!XD) xr[s_] = *(device const half4 *)(x_mat + (uint64_t)(m_start + b_m0) * K + k0_ + s_ * 32u + b_k4); } }
#define MMT_STORE() { for (uint s_ = 0u; s_ < BKS; s_++) { \
            threadgroup half4 * a0 = (threadgroup half4 *)(da0 + s_ * 32u); threadgroup half4 * a1 = (threadgroup half4 *)(da1 + s_ * 32u); \
            const uint u0 = w0[s_], u1 = w1[s_]; \
            a0[0] = half4((as_type<half2>(( u0       & 0x00030003u) | 0x64006400u) - bias) * sc0, (as_type<half2>(((u0 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
            a0[1] = half4((as_type<half2>(((u0 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc0, (as_type<half2>(((u0 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc0); \
            a1[0] = half4((as_type<half2>(( u1       & 0x00030003u) | 0x64006400u) - bias) * sc1, (as_type<half2>(((u1 >> 2) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
            a1[1] = half4((as_type<half2>(((u1 >> 4) & 0x00030003u) | 0x64006400u) - bias) * sc1, (as_type<half2>(((u1 >> 6) & 0x00030003u) | 0x64006400u) - bias) * sc1); \
            if (!XD) *(threadgroup half4 *)(sb + b_m0 * STR + s_ * 32u + b_k4) = xr[s_]; } }

    const uint nsteps = K / BK;
    MMT_FETCH(0u);
    MMT_STORE();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0u; st < nsteps; st++) {
        const bool more = (st + 1u < nsteps);
        if (more) MMT_FETCH(st + 1u);
        const uint k0 = st * BK;
        for (uint ks = 0u; ks < BK; ks += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], xsg + (uint64_t)(i * 8u) * K + k0 + ks, K, ulong2(0, 0), true);
            for (uint j = 0; j < 4; j++) simdgroup_load(mb[j], sa + (sg_n * 32u + j * 8u) * STR + ks, STR);
            for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], mb[j], ma[i], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) MMT_STORE();
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef MMT_FETCH
#undef MMT_STORE
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], dst + (uint64_t)(m_start + sg_m * 32u + i * 8u) * N + n_start + sg_n * 32u + j * 8u, N, ulong2(0, 0), true);
}
template [[host_name("ht_k32")]] kernel void mmt<1, 1>(device const uint4 *, device const half4 *, device const half *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
template [[host_name("ht_k64")]] kernel void mmt<2, 1>(device const uint4 *, device const half4 *, device const half *, device float *, constant uint3 &, uint3, uint, ushort, ushort);
