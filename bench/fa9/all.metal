template<uint RB, uint KT, uint STRD, uint LAZY, uint NORS, uint DIRECT, uint SPL>
kernel void fa_v(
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
    threadgroup half Ks[(DIRECT == 1u) ? 8u : KT * STRD];
    threadgroup half Vs[DIRECT ? 8u : KT * STRD];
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
    for (uint kb = 0; kb < kmax; kb += KT) {
        if (DIRECT != 1u) for (uint i = tid; i < KT * 32u; i += (GQA * 32u) * RB) {
            uint r = i >> 5, c = (i & 31u) * 8u;
            uint t = kb + r;
            uint4 kv = uint4(0), vv = uint4(0);
            if (t < kmax) {
                uint64_t off = ((uint64_t)t * N_HEAD_KV + hkv) * 256u + c;
                kv = *(device const uint4 *)(k_cache + off);
                if (!DIRECT) vv = *(device const uint4 *)(v_cache + off);
            }
            *(threadgroup uint4 *)(Ks + r * STRD + c) = kv;
            if (!DIRECT) *(threadgroup uint4 *)(Vs + r * STRD + c) = vv;
        }
        if (DIRECT != 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
        device const half * kd_base = k_cache + ((uint64_t)kb * N_HEAD_KV + hkv) * 256u;
        device const half * vd_base = v_cache + ((uint64_t)kb * N_HEAD_KV + hkv) * 256u;

        simdgroup_float8x8 S[KT / 8u];
        simdgroup_float8x8 Sp[SPL][KT / 8u];
        for (uint p = 0; p < SPL; p++) for (uint j = 0; j < KT / 8u; j++) Sp[p][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kd0 = 0; kd0 < 32; kd0 += SPL) {
            for (uint p = 0; p < SPL; p++) {
                const uint kd = kd0 + p;
                for (uint j = 0; j < KT / 8u; j++) {
                    simdgroup_half8x8 Kb;
                    if (DIRECT == 1u) simdgroup_load(Kb, kd_base + (uint64_t)j * 8u * KV_DIM + kd * 8u, KV_DIM, ulong2(0, 0), true);
                    else simdgroup_load(Kb, Ks + j * 8u * STRD + kd * 8u, STRD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sp[p][j], Qf[kd], Kb, Sp[p][j]);
                }
            }
        }
        for (uint j = 0; j < KT / 8u; j++) {
            S[j] = Sp[0][j];
            for (uint p = 1; p < SPL; p++) {
                S[j].thread_elements()[0] += Sp[p][j].thread_elements()[0];
                S[j].thread_elements()[1] += Sp[p][j].thread_elements()[1];
            }
        }

        float sv[KT / 4u];
        float rmax = -INFINITY;
        for (uint j = 0; j < KT / 8u; j++) {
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
        simdgroup_half8x8 P[KT / 8u];
        for (uint j = 0; j < KT / 8u; j++) {
            float p0 = exp(sv[j * 2] - m_new);
            float p1 = exp(sv[j * 2 + 1] - m_new);
            psum += p0 + p1;
            P[j] = simdgroup_half8x8(0);
            P[j].thread_elements()[0] = (half)p0;
            P[j].thread_elements()[1] = (half)p1;
        }
        l_run = l_run * alpha + psum;
        if (!NORS && (!LAZY || simd_any(alpha != 1.0f))) {
            for (uint i = 0; i < 32; i++) {
                O[i].thread_elements()[0] *= alpha;
                O[i].thread_elements()[1] *= alpha;
            }
        }
        for (uint dj = 0; dj < 32; dj++) {
            for (uint j = 0; j < KT / 8u; j++) {
                simdgroup_half8x8 Vb;
                if (DIRECT) simdgroup_load(Vb, vd_base + (uint64_t)j * 8u * KV_DIM + dj * 8u, KV_DIM);
                else simdgroup_load(Vb, Vs + j * 8u * STRD + dj * 8u, STRD);
                simdgroup_multiply_accumulate(O[dj], P[j], Vb, O[dj]);
            }
        }
        if (DIRECT != 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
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

#define FAV(NAME, RB, KT, STRD, LAZY, NORS, DIRECT, SPL) template [[host_name(NAME)]] kernel void fa_v<RB, KT, STRD, LAZY, NORS, DIRECT, SPL>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
FAV("lazy_s1", 2, 32, 256, 1, 0, 0, 1)
FAV("vdev32", 2, 32, 256, 1, 0, 2, 1)
FAV("vdev64", 2, 64, 256, 1, 0, 2, 1)
FAV("vdev64_rb1", 1, 64, 256, 1, 0, 2, 1)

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
template [[host_name("pv_rb2")]] kernel void fa_pv<2, 0>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("pv_rb2_pipe")]] kernel void fa_pv<2, 1>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("pv_rb4_pipe")]] kernel void fa_pv<4, 1>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
template [[host_name("pv_rb1_pipe")]] kernel void fa_pv<1, 1>(device const float *, device const float *, device const half *, device const half *, device float *, constant uint &, constant uint &, uint2, ushort, ushort);
