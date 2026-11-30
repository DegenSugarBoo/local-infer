// Row-blocked variants of mul_mv_t4_pq2_vt8_f16 (4 activation rows, PQ2-vt8 weights).
// Same decode, same per-output accumulation order (half2 fma chain per 128-block lane,
// then float += (x+y)*scale) as the reference. The only change is how many output rows
// one simdgroup owns, so each x uint4 load is reused across more rows.
// Concatenated after baseline.metal (includes come from there).
//
// Weight layout (PQ2-vt8): for block ib and lane slot it, the 8 rows of an 8-row tile
// occupy 4 uint2 pairs; two consecutive uint4 hold them. Row 4*j + c (c = 0..3) is
// component c of the uint4 at index (ib*8+it)*2 + j. Scales: half2 at ib*4 + pair,
// row 2*pair + q is component q.

// Decode one 32-bit word (16 K-elements as 2-bit fields) and accumulate against
// 4 activation rows. Identical operation order to the reference kernel.
static inline void t4r_row(uint w,
                           uint4 ua0, uint4 ua1, uint4 ub0, uint4 ub1,
                           uint4 uc0, uint4 uc1, uint4 ud0, uint4 ud1,
                           thread half2 &aa, thread half2 &ab, thread half2 &ac, thread half2 &ad) {
    const half2 bias = half2(1025.0h);
    aa = 0; ab = 0; ac = 0; ad = 0;
    half2 v0 = as_type<half2>(( w        & 0x00030003u) | 0x64006400u) - bias; aa = fma(v0, as_type<half2>(ua0.x), aa); ab = fma(v0, as_type<half2>(ub0.x), ab); ac = fma(v0, as_type<half2>(uc0.x), ac); ad = fma(v0, as_type<half2>(ud0.x), ad);
    half2 v1 = as_type<half2>(((w >> 2)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v1, as_type<half2>(ua0.y), aa); ab = fma(v1, as_type<half2>(ub0.y), ab); ac = fma(v1, as_type<half2>(uc0.y), ac); ad = fma(v1, as_type<half2>(ud0.y), ad);
    half2 v2 = as_type<half2>(((w >> 4)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v2, as_type<half2>(ua0.z), aa); ab = fma(v2, as_type<half2>(ub0.z), ab); ac = fma(v2, as_type<half2>(uc0.z), ac); ad = fma(v2, as_type<half2>(ud0.z), ad);
    half2 v3 = as_type<half2>(((w >> 6)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v3, as_type<half2>(ua0.w), aa); ab = fma(v3, as_type<half2>(ub0.w), ab); ac = fma(v3, as_type<half2>(uc0.w), ac); ad = fma(v3, as_type<half2>(ud0.w), ad);
    half2 v4 = as_type<half2>(((w >> 8)  & 0x00030003u) | 0x64006400u) - bias; aa = fma(v4, as_type<half2>(ua1.x), aa); ab = fma(v4, as_type<half2>(ub1.x), ab); ac = fma(v4, as_type<half2>(uc1.x), ac); ad = fma(v4, as_type<half2>(ud1.x), ad);
    half2 v5 = as_type<half2>(((w >> 10) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v5, as_type<half2>(ua1.y), aa); ab = fma(v5, as_type<half2>(ub1.y), ab); ac = fma(v5, as_type<half2>(uc1.y), ac); ad = fma(v5, as_type<half2>(ud1.y), ad);
    half2 v6 = as_type<half2>(((w >> 12) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v6, as_type<half2>(ua1.z), aa); ab = fma(v6, as_type<half2>(ub1.z), ab); ac = fma(v6, as_type<half2>(uc1.z), ac); ad = fma(v6, as_type<half2>(ud1.z), ad);
    half2 v7 = as_type<half2>(((w >> 14) & 0x00030003u) | 0x64006400u) - bias; aa = fma(v7, as_type<half2>(ua1.w), aa); ab = fma(v7, as_type<half2>(ub1.w), ab); ac = fma(v7, as_type<half2>(uc1.w), ac); ad = fma(v7, as_type<half2>(ud1.w), ad);
}

// Variant A: each simdgroup owns 4 rows (rows 4*sgitg .. 4*sgitg+3 of the 8-row tile).
// Launch with 32 x 2 threads per threadgroup, grid (N+7)/8.
// Per block, one uint4 of weights is loaded per lane (4 rows), x is loaded once per simdgroup.
kernel void mul_mv_t4r4_pq2_vt8_f16(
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
    const uint first_row = sg_idx * 8u + (uint)sgitg * 4u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint4 * t_qs4 = w_qs + ((uint64_t)sg_idx * nb) * 16u;
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    // [row r][token t]
    float s[4][4];
    for (int r = 0; r < 4; r++) for (int t = 0; t < 4; t++) s[r][t] = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        uint4 wq = t_qs4[(ib * 8u + it) * 2u + (uint)sgitg];
        half2 scA = t_sc2[ib * 4u + 2u * (uint)sgitg];
        half2 scB = t_sc2[ib * 4u + 2u * (uint)sgitg + 1u];
        for (int r = 0; r < 4; r++) {
            half2 sc = r < 2 ? scA : scB;
            half2 aa, ab, ac, ad;
            t4r_row(wq[r], ua0, ua1, ub0, ub1, uc0, uc1, ud0, ud1, aa, ab, ac, ad);
            half sr = sc[r & 1];
            s[r][0] += float((aa.x + aa.y) * sr);
            s[r][1] += float((ab.x + ab.y) * sr);
            s[r][2] += float((ac.x + ac.y) * sr);
            s[r][3] += float((ad.x + ad.y) * sr);
        }
    }
    for (int r = 0; r < 4; r++) {
        for (int t = 0; t < 4; t++) {
            float tot = simd_sum(s[r][t]);
            if (tiisg == 0 && first_row + (uint)r < N) dst[(uint)t * N + first_row + (uint)r] = tot;
        }
    }
}

// Variant B: one simdgroup owns all 8 rows of the tile.
// Launch with 32 x 1 threads per threadgroup, grid (N+7)/8.
// Per block, two uint4 of weights (8 rows) are loaded per lane; x loaded once.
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
