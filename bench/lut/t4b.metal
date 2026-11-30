// Variants of mul_mv_t4_pq2_vt8_f16 (4 activation rows, PQ2-vt8 weights).
// Concatenated after baseline.metal by bench.m; baseline already provides the includes.

// Shift-free decode: field c (2 bits) sits at bit q of each 16-bit half.
// half = 2^(10-q) + c via exponent (25-q) and OR of c; subtract (2^(10-q)+1) gives c-1 exactly.
static inline half2 t4b_dq(uint x, uint mask, uint magic, uint sub) {
    return as_type<half2>((x & mask) | magic) - as_type<half2>(sub);
}

static inline void t4b_fma4(half2 v, uint a, uint b, uint c, uint d,
                            thread half2 &aa, thread half2 &ab, thread half2 &ac, thread half2 &ad) {
    aa = fma(v, as_type<half2>(a), aa);
    ab = fma(v, as_type<half2>(b), ab);
    ac = fma(v, as_type<half2>(c), ac);
    ad = fma(v, as_type<half2>(d), ad);
}

// Variant A: same layout/grid as t4 (2 rows per simdgroup), cheaper unpack.
// p=0..4 decode straight from w; p=5..7 decode from one shared (w >> 10).
kernel void mul_mv_t4b_pq2_vt8_f16(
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
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float2 s0a = 0, s0b = 0, s0c = 0, s0d = 0;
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
            uint t = w >> 10;
            half2 aa = 0, ab = 0, ac = 0, ad = 0;
            t4b_fma4(t4b_dq(w, 0x00030003u,        0x64006400u, 0x64016401u), ua0.x, ub0.x, uc0.x, ud0.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua0.y, ub0.y, uc0.y, ud0.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua0.z, ub0.z, uc0.z, ud0.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 6,   0x4C004C00u, 0x4C404C40u), ua0.w, ub0.w, uc0.w, ud0.w, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 8,   0x44004400u, 0x45004500u), ua1.x, ub1.x, uc1.x, ud1.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u,        0x64006400u, 0x64016401u), ua1.y, ub1.y, uc1.y, ud1.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua1.z, ub1.z, uc1.z, ud1.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua1.w, ub1.w, uc1.w, ud1.w, aa, ab, ac, ad);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab.x + ab.y) * sc0[r]);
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

// Variant C: one threadgroup owns one 8-row tile. The 4 simdgroups split K (block slots
// ib = sgitg + 4*ix + 16*j), so activations are read once per threadgroup instead of
// once per simdgroup (4x less activation traffic). Each lane keeps 8 rows x 4 act rows.
// Partials are reduced through threadgroup memory.
kernel void mul_mv_t4c_pq2_vt8_f16(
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
    const uint tile = tgpig.x;
    const uint first_row = tile * 8u;
    if (first_row >= N) return;
    const uint ix = tiisg >> 3, it = tiisg & 7u;
    const uint slot = (uint)sgitg + 4u * ix;

    float acc[32];
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    for (uint ib = slot; ib < nb; ib += 16u) {
        device const uint4 * xua = x_u4 + ib * 16u + it * 2u;
        device const uint4 * xub = xua + K8;
        device const uint4 * xuc = xub + K8;
        device const uint4 * xud = xuc + K8;
        uint4 ua0 = xua[0], ua1 = xua[1], ub0 = xub[0], ub1 = xub[1];
        uint4 uc0 = xuc[0], uc1 = xuc[1], ud0 = xud[0], ud1 = xud[1];
        device const uint4 * wq = w_qs + ((tile * nb + ib) * 8u + it) * 2u;
        uint4 q0 = wq[0], q1 = wq[1];
        uint wv[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        device const half2 * sp = w_sc + (tile * nb + ib) * 4u;
        half2 scp[4] = { sp[0], sp[1], sp[2], sp[3] };

        for (int rr = 0; rr < 8; rr++) {
            uint w = wv[rr];
            uint t = w >> 10;
            half2 aa = 0, ab = 0, ac = 0, ad = 0;
            t4b_fma4(t4b_dq(w, 0x00030003u,        0x64006400u, 0x64016401u), ua0.x, ub0.x, uc0.x, ud0.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua0.y, ub0.y, uc0.y, ud0.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua0.z, ub0.z, uc0.z, ud0.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 6,   0x4C004C00u, 0x4C404C40u), ua0.w, ub0.w, uc0.w, ud0.w, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 8,   0x44004400u, 0x45004500u), ua1.x, ub1.x, uc1.x, ud1.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u,        0x64006400u, 0x64016401u), ua1.y, ub1.y, uc1.y, ud1.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua1.z, ub1.z, uc1.z, ud1.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua1.w, ub1.w, uc1.w, ud1.w, aa, ab, ac, ad);
            half2 scpair = scp[rr >> 1];
            half s = (rr & 1) ? scpair.y : scpair.x;
            acc[rr * 4 + 0] += float((aa.x + aa.y) * s);
            acc[rr * 4 + 1] += float((ab.x + ab.y) * s);
            acc[rr * 4 + 2] += float((ac.x + ac.y) * s);
            acc[rr * 4 + 3] += float((ad.x + ad.y) * s);
        }
    }

    threadgroup float red[4][32];
    for (int i = 0; i < 32; i++) {
        float v = simd_sum(acc[i]);
        if (tiisg == 0) red[sgitg][i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint idx = tiisg;               // idx = rr * 4 + m
        if (idx < 32u) {
            float tot = red[0][idx] + red[1][idx] + red[2][idx] + red[3][idx];
            const uint rr = idx >> 2, m = idx & 3u;
            if (first_row + rr < N) dst[m * N + first_row + rr] = tot;
        }
    }
}

// Variant S: t4b math, but the 4 activation rows are staged once per threadgroup in threadgroup
// memory (16 blocks of 128 at a time) instead of each simdgroup re-reading them from device memory.
kernel void mul_mv_t4s_pq2_vt8_f16(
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
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    const uint ltid = (uint)sgitg * 32u + tiisg;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    threadgroup uint4 xs[4][256];
    float2 s0a = 0, s0b = 0, s0c = 0, s0d = 0;
    for (uint b0 = 0; b0 < nb; b0 += 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = ltid; e < 1024u; e += 128u) {
            uint row = e >> 8, off = e & 255u;
            if (b0 + (off >> 4) < nb) xs[row][off] = x_u4[row * K8 + b0 * 16u + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jj = 0; jj < 4u; jj++) {
            uint bl = jj * 4u + ix, ib = b0 + bl;
            if (ib >= nb) break;
            uint xo = bl * 16u + it * 2u;
            uint4 ua0 = xs[0][xo], ua1 = xs[0][xo + 1], ub0 = xs[1][xo], ub1 = xs[1][xo + 1];
            uint4 uc0 = xs[2][xo], uc1 = xs[2][xo + 1], ud0 = xs[3][xo], ud1 = xs[3][xo + 1];
            uint2 wa = t_qs2[(ib * 8u + it) * 4u + sgitg];
            half2 sc0 = t_sc2[ib * 4u + sgitg];
            for (int r = 0; r < 2; r++) {
                uint w = wa[r];
                uint t = w >> 10;
                half2 aa = 0, ab = 0, ac = 0, ad = 0;
                t4b_fma4(t4b_dq(w, 0x00030003u,        0x64006400u, 0x64016401u), ua0.x, ub0.x, uc0.x, ud0.x, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(w, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua0.y, ub0.y, uc0.y, ud0.y, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(w, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua0.z, ub0.z, uc0.z, ud0.z, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(w, 0x00030003u << 6,   0x4C004C00u, 0x4C404C40u), ua0.w, ub0.w, uc0.w, ud0.w, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(w, 0x00030003u << 8,   0x44004400u, 0x45004500u), ua1.x, ub1.x, uc1.x, ud1.x, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(t, 0x00030003u,        0x64006400u, 0x64016401u), ua1.y, ub1.y, uc1.y, ud1.y, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(t, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua1.z, ub1.z, uc1.z, ud1.z, aa, ab, ac, ad);
                t4b_fma4(t4b_dq(t, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua1.w, ub1.w, uc1.w, ud1.w, aa, ab, ac, ad);
                s0a[r] += float((aa.x + aa.y) * sc0[r]);
                s0b[r] += float((ab.x + ab.y) * sc0[r]);
                s0c[r] += float((ac.x + ac.y) * sc0[r]);
                s0d[r] += float((ad.x + ad.y) * sc0[r]);
            }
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

kernel void mul_mv_t4p_pq2_vt8_f16(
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
    const uint first_row = sg_idx * 8u + (uint)sgitg * 2u;
    if (first_row >= N) return;
    const ushort ix = tiisg >> 3, it = tiisg & 7u;
    device const uint2 * t_qs2 = (device const uint2 *)(w_qs + ((uint64_t)sg_idx * nb) * 16u);
    device const half2 * t_sc2 = w_sc + ((uint64_t)sg_idx * nb) * 4u;
    float2 s0a = 0, s0b = 0, s0c = 0, s0d = 0;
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
            uint t = w >> 10;
            half2 aa = 0, ab = 0, ac = 0, ad = 0;
            t4b_fma4(t4b_dq(w, 0x00030003u,        0x64006400u, 0x64016401u), ua0.x, ub0.x, uc0.x, ud0.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua0.y, ub0.y, uc0.y, ud0.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua0.z, ub0.z, uc0.z, ud0.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 6,   0x4C004C00u, 0x4C404C40u), ua0.w, ub0.w, uc0.w, ud0.w, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(w, 0x00030003u << 8,   0x44004400u, 0x45004500u), ua1.x, ub1.x, uc1.x, ud1.x, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u,        0x64006400u, 0x64016401u), ua1.y, ub1.y, uc1.y, ud1.y, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 2,   0x5C005C00u, 0x5C045C04u), ua1.z, ub1.z, uc1.z, ud1.z, aa, ab, ac, ad);
            t4b_fma4(t4b_dq(t, 0x00030003u << 4,   0x54005400u, 0x54105410u), ua1.w, ub1.w, uc1.w, ud1.w, aa, ab, ac, ad);
            s0a[r] += float((aa.x + aa.y) * sc0[r]);
            s0b[r] += float((ab.x + ab.y) * sc0[r]);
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

