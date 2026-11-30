#include <metal_stdlib>
using namespace metal;

// LUT ternary matmul reading PQ2-vt8 weights directly. Group = the 4 weights held in one byte of a vt8 word.
// V=0: 256-entry tables indexed by raw byte. V=1: 81-entry base-3 tables (index computed from byte).
// L=0: [g][e][c], L=1: [g][c][e]; entry = half4 (4 rows). GPT groups per K tile (multiple of 4 = GPT/4 words).
// Thread lid owns n = tg*256*NPT + lid + 256*j (8 adjacent threads = one vt8 tile, adjacent words).

template <uint MC, uint TS, uint L>
inline uint lut_vt8_idx(uint g, uint e, uint c) {
    return L == 0 ? ((g * TS + e) * MC + c) : ((g * MC + c) * TS + e);
}

template <uint MP, uint GPT, uint NPT, uint L, uint V, uint XF = 0>
kernel void lut_vt8_kernel(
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
            tab[lut_vt8_idx<MC, TS, L>(g, e0, c)] = half4(v);
            tab[lut_vt8_idx<MC, TS, L>(g, e1, c)] = half4(-v);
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
                    part[j][c] += float4(tab[lut_vt8_idx<MC, TS, L>(g, e, c)]);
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

#define LUT_VT8_ARGS device const uint*, device const half*, device const void*, device float*, constant uint4&, uint, uint
template [[host_name("lut_vt8_a_mp4_g4_n1_l0")]] kernel void lut_vt8_kernel<4,4,1,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g4_n1_l1")]] kernel void lut_vt8_kernel<4,4,1,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g4_n2_l0")]] kernel void lut_vt8_kernel<4,4,2,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g4_n2_l1")]] kernel void lut_vt8_kernel<4,4,2,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g4_n4_l0")]] kernel void lut_vt8_kernel<4,4,4,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g4_n4_l1")]] kernel void lut_vt8_kernel<4,4,4,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n1_l0")]] kernel void lut_vt8_kernel<4,8,1,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n1_l1")]] kernel void lut_vt8_kernel<4,8,1,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n2_l0")]] kernel void lut_vt8_kernel<4,8,2,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n2_l1")]] kernel void lut_vt8_kernel<4,8,2,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n4_l0")]] kernel void lut_vt8_kernel<4,8,4,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp4_g8_n4_l1")]] kernel void lut_vt8_kernel<4,8,4,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n1_l0")]] kernel void lut_vt8_kernel<8,4,1,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n1_l1")]] kernel void lut_vt8_kernel<8,4,1,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n2_l0")]] kernel void lut_vt8_kernel<8,4,2,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n2_l1")]] kernel void lut_vt8_kernel<8,4,2,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n4_l0")]] kernel void lut_vt8_kernel<8,4,4,0,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_a_mp8_g4_n4_l1")]] kernel void lut_vt8_kernel<8,4,4,1,0>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n1_l0")]] kernel void lut_vt8_kernel<4,4,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n1_l1")]] kernel void lut_vt8_kernel<4,4,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n2_l0")]] kernel void lut_vt8_kernel<4,4,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n2_l1")]] kernel void lut_vt8_kernel<4,4,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n4_l0")]] kernel void lut_vt8_kernel<4,4,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g4_n4_l1")]] kernel void lut_vt8_kernel<4,4,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n1_l0")]] kernel void lut_vt8_kernel<4,8,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n1_l1")]] kernel void lut_vt8_kernel<4,8,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n2_l0")]] kernel void lut_vt8_kernel<4,8,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n2_l1")]] kernel void lut_vt8_kernel<4,8,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n4_l0")]] kernel void lut_vt8_kernel<4,8,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g8_n4_l1")]] kernel void lut_vt8_kernel<4,8,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n1_l0")]] kernel void lut_vt8_kernel<4,16,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n1_l1")]] kernel void lut_vt8_kernel<4,16,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n2_l0")]] kernel void lut_vt8_kernel<4,16,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n2_l1")]] kernel void lut_vt8_kernel<4,16,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n4_l0")]] kernel void lut_vt8_kernel<4,16,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g16_n4_l1")]] kernel void lut_vt8_kernel<4,16,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n1_l0")]] kernel void lut_vt8_kernel<4,32,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n1_l1")]] kernel void lut_vt8_kernel<4,32,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n2_l0")]] kernel void lut_vt8_kernel<4,32,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n2_l1")]] kernel void lut_vt8_kernel<4,32,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n4_l0")]] kernel void lut_vt8_kernel<4,32,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp4_g32_n4_l1")]] kernel void lut_vt8_kernel<4,32,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n1_l0")]] kernel void lut_vt8_kernel<8,4,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n1_l1")]] kernel void lut_vt8_kernel<8,4,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n2_l0")]] kernel void lut_vt8_kernel<8,4,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n2_l1")]] kernel void lut_vt8_kernel<8,4,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n4_l0")]] kernel void lut_vt8_kernel<8,4,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g4_n4_l1")]] kernel void lut_vt8_kernel<8,4,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n1_l0")]] kernel void lut_vt8_kernel<8,8,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n1_l1")]] kernel void lut_vt8_kernel<8,8,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n2_l0")]] kernel void lut_vt8_kernel<8,8,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n2_l1")]] kernel void lut_vt8_kernel<8,8,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n4_l0")]] kernel void lut_vt8_kernel<8,8,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n4_l1")]] kernel void lut_vt8_kernel<8,8,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n1_l0")]] kernel void lut_vt8_kernel<8,16,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n1_l1")]] kernel void lut_vt8_kernel<8,16,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n2_l0")]] kernel void lut_vt8_kernel<8,16,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n2_l1")]] kernel void lut_vt8_kernel<8,16,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n4_l0")]] kernel void lut_vt8_kernel<8,16,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n4_l1")]] kernel void lut_vt8_kernel<8,16,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n1_l0")]] kernel void lut_vt8_kernel<16,4,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n1_l1")]] kernel void lut_vt8_kernel<16,4,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n2_l0")]] kernel void lut_vt8_kernel<16,4,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n2_l1")]] kernel void lut_vt8_kernel<16,4,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n4_l0")]] kernel void lut_vt8_kernel<16,4,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g4_n4_l1")]] kernel void lut_vt8_kernel<16,4,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n1_l0")]] kernel void lut_vt8_kernel<16,8,1,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n1_l1")]] kernel void lut_vt8_kernel<16,8,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n2_l0")]] kernel void lut_vt8_kernel<16,8,2,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n2_l1")]] kernel void lut_vt8_kernel<16,8,2,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n4_l0")]] kernel void lut_vt8_kernel<16,8,4,0,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp16_g8_n4_l1")]] kernel void lut_vt8_kernel<16,8,4,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g16_n4_l1_xf32")]] kernel void lut_vt8_kernel<8,16,4,1,1,1>(LUT_VT8_ARGS);
template [[host_name("lut_vt8_b_mp8_g8_n1_l1_xf32")]] kernel void lut_vt8_kernel<8,8,1,1,1,1>(LUT_VT8_ARGS);
