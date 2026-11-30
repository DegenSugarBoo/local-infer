// Split-K variants of mul_mv_t4_pq2_vt8_f16 with NSG simdgroups per threadgroup.
// One threadgroup owns one 8-row tile (grid = (N+7)/8, threads = 32 x NSG). Each simdgroup
// takes block slots ib = sgitg + NSG*ix + 4*NSG*j, so each weight block is decoded once per
// threadgroup and applied to all 4 activation rows. Same decode/accumulate math as t4b/t4c.
// Partials are reduced through threadgroup memory: red[NSG][32].
// Concatenated after t4b.metal (uses t4b_dq / t4b_fma4).

template <uint NSG>
kernel void mul_mv_t4k_impl(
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
    const uint ix = (uint)tiisg >> 3, it = (uint)tiisg & 7u;
    const uint slot = (uint)sgitg + NSG * ix;

    float acc[32];
    for (int i = 0; i < 32; i++) acc[i] = 0.0f;

    for (uint ib = slot; ib < nb; ib += 4u * NSG) {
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

    threadgroup float red[NSG][32];
    for (int i = 0; i < 32; i++) {
        float v = simd_sum(acc[i]);
        if (tiisg == 0) red[sgitg][i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < 32) {
        const uint idx = (uint)tiisg;         // idx = rr * 4 + m
        float tot = 0.0f;
        for (uint s = 0; s < NSG; s++) tot += red[s][idx];
        const uint rr = idx >> 2, m = idx & 3u;
        if (first_row + rr < N) dst[m * N + first_row + rr] = tot;
    }
}

template [[host_name("mul_mv_t4k4_pq2_vt8_f16")]]  [[kernel]] decltype(mul_mv_t4k_impl<4>)  mul_mv_t4k_impl<4>;
template [[host_name("mul_mv_t4k8_pq2_vt8_f16")]]  [[kernel]] decltype(mul_mv_t4k_impl<8>)  mul_mv_t4k_impl<8>;
template [[host_name("mul_mv_t4k16_pq2_vt8_f16")]] [[kernel]] decltype(mul_mv_t4k_impl<16>) mul_mv_t4k_impl<16>;
template [[host_name("mul_mv_t4k2_pq2_vt8_f16")]]  [[kernel]] decltype(mul_mv_t4k_impl<2>)  mul_mv_t4k_impl<2>;
