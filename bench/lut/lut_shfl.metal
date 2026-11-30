// Ternary matmul via register subset-sum tables + simd_shuffle lookups. See pack_lut_shfl.h for layout.
#include <metal_stdlib>
using namespace metal;

template <int MPAD, int NPT, int SG>
kernel void shfl_kernel(
    device const uint2  * w   [[buffer(0)]],
    device const half   * sc  [[buffer(1)]],
    device const half4  * xt  [[buffer(2)]],
    device       float  * dst [[buffer(3)]],
    constant     uint4  & dims [[buffer(4)]],
    uint  tg   [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr int R = MPAD / 4;
    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint base = (tg * SG + sg) * (32u * NPT);
    const uint nb = K / 128u;
    const uint mask = lane & 15u;
    const uint half_sel = lane >> 4;

    float4 acc[NPT][R];
    for (int j = 0; j < NPT; j++) for (int r = 0; r < R; r++) acc[j][r] = float4(0.0f);

    device const uint2 * wp = w + base + lane;
    device const half  * sp = sc + base + lane;

    for (uint kb = 0; kb < nb; kb++) {
        float s[NPT];
        for (int j = 0; j < NPT; j++) s[j] = float(sp[(uint64_t)kb * N + 32u * j]);
        for (uint c = 0; c < 4; c++) {
            const uint kc = kb * 4u + c;
            uint2 wv[NPT];
            for (int j = 0; j < NPT; j++) wv[j] = wp[(uint64_t)kc * N + 32u * j];
            half4 part[NPT][R];
            for (int j = 0; j < NPT; j++) for (int r = 0; r < R; r++) part[j][r] = half4(0.0h);
            #pragma unroll
            for (int h = 0; h < 4; h++) {
                // table entry for group (2h + half_sel), subset mask
                const uint k0 = kc * 32u + 4u * (2u * h + half_sel);
                half4 T[R];
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    half4 x0 = xt[(k0 + 0) * R + r];
                    half4 x1 = xt[(k0 + 1) * R + r];
                    half4 x2 = xt[(k0 + 2) * R + r];
                    half4 x3 = xt[(k0 + 3) * R + r];
                    half4 a = ((mask & 1u) ? x0 : half4(0.0h)) + ((mask & 2u) ? x1 : half4(0.0h));
                    half4 b = ((mask & 4u) ? x2 : half4(0.0h)) + ((mask & 8u) ? x3 : half4(0.0h));
                    T[r] = a + b;
                }
                #pragma unroll
                for (int j = 0; j < NPT; j++) {
                    const uint pb = (wv[j].x >> (8 * h)) & 0xFFu;
                    const uint qb = (wv[j].y >> (8 * h)) & 0xFFu;
                    const ushort p0 = pb & 15u,        p1 = 16u + (pb >> 4);
                    const ushort q0 = qb & 15u,        q1 = 16u + (qb >> 4);
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        half4 d = simd_shuffle(T[r], p0) - simd_shuffle(T[r], q0)
                                + simd_shuffle(T[r], p1) - simd_shuffle(T[r], q1);
                        part[j][r] += d;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < NPT; j++)
                #pragma unroll
                for (int r = 0; r < R; r++)
                    acc[j][r] += float4(part[j][r]) * s[j];
        }
    }

    for (int j = 0; j < NPT; j++) {
        const uint n = base + lane + 32u * j;
        for (int r = 0; r < R; r++)
            for (int i = 0; i < 4; i++) {
                uint m = r * 4 + i;
                if (m < M) dst[(uint64_t)m * N + n] = acc[j][r][i];
            }
    }
}

#define SHFL_INST(MP, NPT, SG) \
    template [[host_name("shfl_mp" #MP "_n" #NPT "_s" #SG)]] kernel void shfl_kernel<MP, NPT, SG>( \
        device const uint2 *, device const half *, device const half4 *, device float *, \
        constant uint4 &, uint, ushort, ushort);

SHFL_INST(4, 1, 4)
SHFL_INST(4, 2, 4)
SHFL_INST(4, 4, 4)
SHFL_INST(4, 8, 4)
SHFL_INST(4, 4, 8)
SHFL_INST(8, 2, 4)
SHFL_INST(8, 4, 4)
SHFL_INST(8, 4, 8)
SHFL_INST(8, 8, 4)
SHFL_INST(16, 1, 4)
SHFL_INST(16, 2, 4)
SHFL_INST(16, 4, 4)
SHFL_INST(16, 2, 8)
SHFL_INST(32, 1, 4)
SHFL_INST(32, 2, 4)
SHFL_INST(32, 1, 8)
SHFL_INST(32, 2, 8)
