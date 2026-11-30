#include <metal_stdlib>
using namespace metal;

// Multiplication-free-ish ternary LUT matmul (threadgroup-memory tables). Needs baseline.metal's includes only.
// Weight layout: uint32 [K/16][N], byte j of word (kc,n) = base-3 digit d for group g=4*kc+j (4 weights).
// Table layouts: L0 = [g][d][c], L1 = [g][c][d]; entry = half4 (4 rows).

template <uint MC, uint L>
inline uint lut_tg_idx(uint g, uint d, uint c) {
    return L == 0 ? ((g * 81u + d) * MC + c) : ((g * MC + c) * 81u + d);
}

template <uint MP, uint GPT, uint NPT, uint L>
kernel void lut_tg_kernel(
    device const uint  * w_pk   [[buffer(0)]],
    device const half  * w_sc   [[buffer(1)]],
    device const half4 * x_t    [[buffer(2)]],
    device       float * dst    [[buffer(3)]],
    constant     uint4 & dims   [[buffer(4)]], // K, N, M, Mpad
    uint  tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
    constexpr uint MC = MP / 4u;
    constexpr uint KT = 4u * GPT;
    constexpr uint NTAB = GPT * 41u * MC;
    threadgroup half4 xs[KT * MC];
    threadgroup half4 tab[GPT * 81u * MC];

    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint nbase = tg * (256u * NPT) + lid;

    float4 acc[NPT][MC];
    for (uint j = 0; j < NPT; j++)
        for (uint c = 0; c < MC; c++) acc[j][c] = float4(0.0f);

    const uint ntiles = K / KT;
    for (uint t = 0; t < ntiles; t++) {
        const uint k0 = t * KT;
        // (1) stage x tile
        for (uint i = lid; i < KT * MC; i += 256u) xs[i] = x_t[k0 * MC + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (2) build tables for d <= 40, mirror for 80-d
        for (uint i = lid; i < NTAB; i += 256u) {
            const uint c = i % MC;
            const uint r = i / MC;
            const uint d = r % 41u;
            const uint g = r / 41u;
            const int d0 = int(d % 3u) - 1;
            const int d1 = int((d / 3u) % 3u) - 1;
            const int d2 = int((d / 9u) % 3u) - 1;
            const int d3 = int(d / 27u) - 1;
            const uint kb = 4u * g;
            float4 v = float(d0) * float4(xs[(kb + 0u) * MC + c])
                     + float(d1) * float4(xs[(kb + 1u) * MC + c])
                     + float(d2) * float4(xs[(kb + 2u) * MC + c])
                     + float(d3) * float4(xs[(kb + 3u) * MC + c]);
            tab[lut_tg_idx<MC, L>(g, d, c)] = half4(v);
            tab[lut_tg_idx<MC, L>(g, 80u - d, c)] = half4(-v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (3) lookups
        const uint g0 = t * GPT;
        const uint kc = g0 >> 2;
        const uint sh = (g0 & 3u) * 8u;
        const uint sb = g0 >> 5; // 128 weights = 32 groups
        for (uint j = 0; j < NPT; j++) {
            const uint n = nbase + 256u * j;
            uint w[(GPT + 3u) / 4u];
            for (uint q = 0; q < (GPT + 3u) / 4u; q++) w[q] = w_pk[(kc + q) * N + n];
            if (GPT < 4u) w[0] >>= sh;
            const float sc = float(w_sc[sb * N + n]);
            float4 part[MC];
            for (uint c = 0; c < MC; c++) part[c] = float4(0.0f);
            for (uint g = 0; g < GPT; g++) {
                const uint d = (w[g >> 2] >> ((g & 3u) * 8u)) & 0xffu;
                for (uint c = 0; c < MC; c++)
                    part[c] += float4(tab[lut_tg_idx<MC, L>(g, d, c)]);
            }
            for (uint c = 0; c < MC; c++) acc[j][c] += part[c] * sc;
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

#define LUT_TG_ARGS device const uint*, device const half*, device const half4*, device float*, constant uint4&, uint, uint

template [[host_name("lut_tg_mp4_g4_n1_l0")]] kernel void lut_tg_kernel<4,4,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp4_g4_n2_l0")]] kernel void lut_tg_kernel<4,4,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp4_g4_n4_l0")]] kernel void lut_tg_kernel<4,4,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp4_g8_n1_l0")]] kernel void lut_tg_kernel<4,8,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp4_g8_n2_l0")]] kernel void lut_tg_kernel<4,8,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp4_g8_n4_l0")]] kernel void lut_tg_kernel<4,8,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n1_l0")]] kernel void lut_tg_kernel<8,4,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n1_l1")]] kernel void lut_tg_kernel<8,4,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n2_l0")]] kernel void lut_tg_kernel<8,4,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n2_l1")]] kernel void lut_tg_kernel<8,4,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n4_l0")]] kernel void lut_tg_kernel<8,4,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g4_n4_l1")]] kernel void lut_tg_kernel<8,4,4,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n1_l0")]] kernel void lut_tg_kernel<8,8,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n1_l1")]] kernel void lut_tg_kernel<8,8,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n2_l0")]] kernel void lut_tg_kernel<8,8,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n2_l1")]] kernel void lut_tg_kernel<8,8,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n4_l0")]] kernel void lut_tg_kernel<8,8,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp8_g8_n4_l1")]] kernel void lut_tg_kernel<8,8,4,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n1_l0")]] kernel void lut_tg_kernel<16,4,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n1_l1")]] kernel void lut_tg_kernel<16,4,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n2_l0")]] kernel void lut_tg_kernel<16,4,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n2_l1")]] kernel void lut_tg_kernel<16,4,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n4_l0")]] kernel void lut_tg_kernel<16,4,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g4_n4_l1")]] kernel void lut_tg_kernel<16,4,4,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n1_l0")]] kernel void lut_tg_kernel<16,8,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n1_l1")]] kernel void lut_tg_kernel<16,8,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n2_l0")]] kernel void lut_tg_kernel<16,8,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n2_l1")]] kernel void lut_tg_kernel<16,8,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n4_l0")]] kernel void lut_tg_kernel<16,8,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp16_g8_n4_l1")]] kernel void lut_tg_kernel<16,8,4,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n1_l0")]] kernel void lut_tg_kernel<32,2,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n1_l1")]] kernel void lut_tg_kernel<32,2,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n2_l0")]] kernel void lut_tg_kernel<32,2,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n2_l1")]] kernel void lut_tg_kernel<32,2,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n4_l0")]] kernel void lut_tg_kernel<32,2,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g2_n4_l1")]] kernel void lut_tg_kernel<32,2,4,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n1_l0")]] kernel void lut_tg_kernel<32,4,1,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n1_l1")]] kernel void lut_tg_kernel<32,4,1,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n2_l0")]] kernel void lut_tg_kernel<32,4,2,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n2_l1")]] kernel void lut_tg_kernel<32,4,2,1>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n4_l0")]] kernel void lut_tg_kernel<32,4,4,0>(LUT_TG_ARGS);
template [[host_name("lut_tg_mp32_g4_n4_l1")]] kernel void lut_tg_kernel<32,4,4,1>(LUT_TG_ARGS);
