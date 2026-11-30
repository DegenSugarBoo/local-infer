#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Hardware STREAM bandwidth probe (coalesced float4 read, 0 DCE)
// ---------------------------------------------------------------------------
kernel void stream_read_f32_4(
    device const float4 * inp [[buffer(0)]],
    device       float  * out [[buffer(1)]],
    constant     uint   & N4  [[buffer(2)]],
    uint gid   [[thread_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint tg    [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint grid  [[threads_per_grid]]
) {
    float4 acc = float4(0.0f);
    for (uint i = gid; i < N4; i += grid) {
        acc += inp[i];
    }
    float sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    threadgroup float sh[8];
    if (tiisg == 0) sh[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = 0.0f;
        uint nsg = 256 / 32;
        for (uint s = 0; s < nsg; s++) tot += sh[s];
        out[tg] = tot;
    }
}

// ---------------------------------------------------------------------------
// 2. Baseline Q2_0 (group-64, 18B/block) MatVec: row-major block_q2_0
//    d (half, 2B) + qs[16] (16B) -> 18B per 64 weights (2.25 bpw)
//    Note: non-4B aligned stride when K=5120? nb=80, 80*18=1440B (16B aligned!)
// ---------------------------------------------------------------------------
struct block_q2_0 {
    half d;
    uint8_t qs[16];
};

// Base-4 collapse Q2_0 (same math as llama.cpp Metal kernel_mul_mv_q2_0_f32)
// 1 simdgroup (32 threads) handles NR0 rows; 4 threads per block (ix=0..7, il=0..3)
template<int NR0, int NSG>
kernel void mul_mv_q2_0_f32(
    device const char  * src0 [[buffer(0)]],
    device const float * src1 [[buffer(1)]],
    device       float * dst  [[buffer(2)]],
    constant     uint2 & dims [[buffer(3)]], // dims.x = K, dims.y = N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 64u;
    const uint first_row = (tgpig.x * NSG + sgitg) * NR0;
    const uint row_stride = nb * sizeof(block_q2_0);

    device const block_q2_0 * ax[NR0];
    for (int r = 0; r < NR0; r++) {
        uint row = min(first_row + (uint)r, N - 1u);
        ax[r] = (device const block_q2_0 *)(src0 + (uint64_t)row * row_stride);
    }

    const ushort ix = tiisg >> 2;        // 0..7
    const ushort it = tiisg & 3;         // 0..3
    const ushort il = it * 16;

    float yl[16];
    float sumf[NR0] = {0.0f};
    device const float * yb = src1 + ix * 64u + il;

    for (uint ib = ix; ib < nb; ib += 8u) {
        float sumy = 0.0f;
        for (short j = 0; j < 4; j++) {
            const float y0 = yb[4 * j + 0];
            const float y1 = yb[4 * j + 1];
            const float y2 = yb[4 * j + 2];
            const float y3 = yb[4 * j + 3];
            sumy += (y0 + y1) + (y2 + y3);
            yl[4 * j + 0] = y3 - 4.0f * y2;
            yl[4 * j + 1] = y2 - 4.0f * y1;
            yl[4 * j + 2] = y1 - 4.0f * y0;
            yl[4 * j + 3] = y0;
        }
        for (int r = 0; r < NR0; r++) {
            device const block_q2_0 * qb = ax[r] + ib;
            device const uint8_t * qs = qb->qs + it * 4;
            float acc = 0.0f;
            for (short j = 0; j < 4; j++) {
                const float b = (float)qs[j];
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * yl[4 * j + 0];
                acc += floor(16.0f * u) * yl[4 * j + 1];
                acc += floor(64.0f * u) * yl[4 * j + 2];
                acc +=               b  * yl[4 * j + 3];
            }
            sumf[r] += (float)qb->d * (acc - sumy);
        }
        yb += 64u * 8u;
    }

    for (int r = 0; r < NR0; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

template [[host_name("mul_mv_q2_0_r8_s2")]] kernel void mul_mv_q2_0_f32<8, 2>(device const char *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_q2_0_r4_s2")]] kernel void mul_mv_q2_0_f32<4, 2>(device const char *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);

// ---------------------------------------------------------------------------
// 3. PQ2_0-SoA / Coalesced 2-bit g128 (2.125 bpw, no bias) with Pre-Staged Coefs
//    Layout: row tiles of NR0 rows; within each (row_tile, block_group_of_4):
//    - 4 blocks * 8 words = 32 uint32 words per row? Wait:
//      Simpler coalesced layout for 32 threads in simdgroup covering 4 g128 blocks (512 weights) per step:
//      8 threads per block (it = 0..7, ix = 0..3).
//      In row-tile of NR0 rows: for each step ib_outer (4 blocks = 512 weights):
//        scales: half [NR0][4] -> or loaded per block
//        qs: uint32 [NR0][32] (where lane t=0..31 loads qs[r * 32 + t] -> contiguous 128B cache lines!)
//      Wait: even simpler & 100% 16B aligned:
//      Per block of 128 weights (32 uint8 = 8 uint32), 8 lanes read 1 uint32 each.
//      If we interleave NR0 rows at block granularity or word granularity:
//        packed_words[(row_tile * nb + ib) * (NR0 * 8) + r * 8 + it] (contiguous for it=0..7 across r=0..NR0-1!)
//      AND scales[(row_tile * nb + ib) * NR0 + r]!
//      32 lanes read 4 blocks * 8 lanes = 32 contiguous uint32 per row, 0 row stride gaps!
// ---------------------------------------------------------------------------
// Pre-stage base-4 collapse coefficients for g128 (16 floats + 1 sumy per 16 weights? No:
// stride 17 floats per sub-block of 16, or 16 floats + sumy packed as coef[17*sub]!).
// Actually: 16 weights -> 16 coefs + 1 sumy -> 128 weights -> 128 coefs + 8 sumy = 136 floats!
kernel void prestage_pq2_coef(
    device const float * src1 [[buffer(0)]],
    device       float * coef [[buffer(1)]],
    constant     uint  & K    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sub = gid; // 0 .. K/16 - 1
    if (sub * 16u >= K) return;
    uint ib = sub >> 3;
    uint it = sub & 7u;
    device const float * yb = src1 + sub * 16u;
    device float * out = coef + ib * 136u;
    float sumy = 0.0f;
    float yl[16];
    for (short j = 0; j < 4; j++) {
        const float y0 = yb[4 * j + 0];
        const float y1 = yb[4 * j + 1];
        const float y2 = yb[4 * j + 2];
        const float y3 = yb[4 * j + 3];
        sumy += (y0 + y1) + (y2 + y3);
        yl[4 * j + 0] = y3 - 4.0f * y2;
        yl[4 * j + 1] = y2 - 4.0f * y1;
        yl[4 * j + 2] = y1 - 4.0f * y0;
        yl[4 * j + 3] = y0;
    }
    device float4 * o4 = (device float4 *)(out + it * 16u);
    o4[0] = float4(yl[0],  yl[1],  yl[2],  yl[3]);
    o4[1] = float4(yl[4],  yl[5],  yl[6],  yl[7]);
    o4[2] = float4(yl[8],  yl[9],  yl[10], yl[11]);
    o4[3] = float4(yl[12], yl[13], yl[14], yl[15]);
    out[128u + it] = sumy;
}

// PQ2_0 SoA tiled MatVec with pre-staged coefficients:
// Weight buffer layout (for tile size NR0):
//   For each row_tile = 0 .. ceil(N/NR0)-1:
//     For each block ib = 0 .. K/128 - 1:
//       qs: uint32[NR0 * 8]   (8 uint32 per row, 128 2-bit codes)
//       d:  half[NR0]         (padded to 16B if NR0*2 not mult of 16)
template<int NR0, int NSG>
kernel void mul_mv_pq2_soa_coef(
    device const uint  * w_qs     [[buffer(0)]],
    device const half  * w_scales [[buffer(1)]],
    device const float * coef     [[buffer(2)]],
    device       float * dst      [[buffer(3)]],
    constant     uint2 & dims     [[buffer(4)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint sg_idx = tgpig.x * NSG + sgitg;
    const uint first_row = sg_idx * NR0;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3; // 0..3
    const ushort it = tiisg & 7u; // 0..7

    device const uint * tile_qs = w_qs + (uint64_t)sg_idx * nb * (NR0 * 8u);
    device const half * tile_sc = w_scales + (uint64_t)sg_idx * nb * NR0;

    float sumf[NR0] = {0.0f};

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float * cp = coef + ib * 136u;
        device const float4 * c4 = (device const float4 *)(cp + it * 16u);
        const float4 v0 = c4[0];
        const float4 v1 = c4[1];
        const float4 v2 = c4[2];
        const float4 v3 = c4[3];
        const float sumy = cp[128u + it];

        device const uint * bqs = tile_qs + (uint64_t)ib * (NR0 * 8u) + it;
        device const half * bsc = tile_sc + (uint64_t)ib * NR0;

        for (int r = 0; r < NR0; r++) {
            const uint word = bqs[r * 8u];
            float acc = 0.0f;
            {
                const float b = (float)(word & 0xffu);
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * v0[0] + floor(16.0f * u) * v0[1] + floor(64.0f * u) * v0[2] + b * v0[3];
            }
            {
                const float b = (float)((word >> 8) & 0xffu);
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * v1[0] + floor(16.0f * u) * v1[1] + floor(64.0f * u) * v1[2] + b * v1[3];
            }
            {
                const float b = (float)((word >> 16) & 0xffu);
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * v2[0] + floor(16.0f * u) * v2[1] + floor(64.0f * u) * v2[2] + b * v2[3];
            }
            {
                const float b = (float)(word >> 24);
                const float u = b * (1.0f / 256.0f);
                acc += floor( 4.0f * u) * v3[0] + floor(16.0f * u) * v3[1] + floor(64.0f * u) * v3[2] + b * v3[3];
            }
            sumf[r] += (float)bsc[r] * (acc - sumy);
        }
    }

    for (int r = 0; r < NR0; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

template [[host_name("mul_mv_pq2_soa_coef_r4_s2")]] kernel void mul_mv_pq2_soa_coef<4, 2>(device const uint *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_pq2_soa_coef_r8_s2")]] kernel void mul_mv_pq2_soa_coef<8, 2>(device const uint *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_pq2_soa_coef_r8_s1")]] kernel void mul_mv_pq2_soa_coef<8, 1>(device const uint *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);

// ---------------------------------------------------------------------------
// 4. PQ2_0-SoA qdot (integer mask-and-accumulate, pre-scaled half/float x)
//    Same 2.125 bpw weight buffer, compares qdot ALU vs float-collapse ALU!
// ---------------------------------------------------------------------------
kernel void prestage_pq2_qdot(
    device const float * src1 [[buffer(0)]],
    device       float * coef [[buffer(1)]], // 136 floats per 128-block
    constant     uint  & K    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint sub = gid;
    if (sub * 16u >= K) return;
    uint ib = sub >> 3;
    uint it = sub & 7u;
    device const float * yb = src1 + sub * 16u;
    device float * out = coef + ib * 136u;
    float sumy = 0.0f;
    float xt[16];
    for (short j = 0; j < 4; j++) {
        const float x0 = yb[4 * j + 0];
        const float x1 = yb[4 * j + 1];
        const float x2 = yb[4 * j + 2];
        const float x3 = yb[4 * j + 3];
        sumy += (x0 + x1) + (x2 + x3);
        xt[4 * j + 0] = x0;
        xt[4 * j + 1] = x1 * 0.25f;
        xt[4 * j + 2] = x2 * 0.0625f;
        xt[4 * j + 3] = x3 * 0.015625f;
    }
    device float4 * o4 = (device float4 *)(out + it * 16u);
    o4[0] = float4(xt[0],  xt[1],  xt[2],  xt[3]);
    o4[1] = float4(xt[4],  xt[5],  xt[6],  xt[7]);
    o4[2] = float4(xt[8],  xt[9],  xt[10], xt[11]);
    o4[3] = float4(xt[12], xt[13], xt[14], xt[15]);
    out[128u + it] = sumy;
}

template<int NR0, int NSG>
kernel void mul_mv_pq2_soa_qdot(
    device const uint  * w_qs     [[buffer(0)]],
    device const half  * w_scales [[buffer(1)]],
    device const float * coef     [[buffer(2)]],
    device       float * dst      [[buffer(3)]],
    constant     uint2 & dims     [[buffer(4)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint sg_idx = tgpig.x * NSG + sgitg;
    const uint first_row = sg_idx * NR0;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3;
    const ushort it = tiisg & 7u;

    device const uint * tile_qs = w_qs + (uint64_t)sg_idx * nb * (NR0 * 8u);
    device const half * tile_sc = w_scales + (uint64_t)sg_idx * nb * NR0;

    float sumf[NR0] = {0.0f};

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float * cp = coef + ib * 136u;
        device const float4 * c4 = (device const float4 *)(cp + it * 16u);
        const float4 v0 = c4[0];
        const float4 v1 = c4[1];
        const float4 v2 = c4[2];
        const float4 v3 = c4[3];
        const float sumy = cp[128u + it];

        device const uint * bqs = tile_qs + (uint64_t)ib * (NR0 * 8u) + it;
        device const half * bsc = tile_sc + (uint64_t)ib * NR0;

        for (int r = 0; r < NR0; r++) {
            const uint word = bqs[r * 8u];
            const uint b0 = word & 0xffu;
            const uint b1 = (word >> 8u) & 0xffu;
            const uint b2 = (word >> 16u) & 0xffu;
            const uint b3 = word >> 24u;
            float acc = 0.0f;
            acc += v0[0] * float(b0 & 0x03u) + v0[1] * float(b0 & 0x0cu) + v0[2] * float(b0 & 0x30u) + v0[3] * float(b0 & 0xc0u);
            acc += v1[0] * float(b1 & 0x03u) + v1[1] * float(b1 & 0x0cu) + v1[2] * float(b1 & 0x30u) + v1[3] * float(b1 & 0xc0u);
            acc += v2[0] * float(b2 & 0x03u) + v2[1] * float(b2 & 0x0cu) + v2[2] * float(b2 & 0x30u) + v2[3] * float(b2 & 0xc0u);
            acc += v3[0] * float(b3 & 0x03u) + v3[1] * float(b3 & 0x0cu) + v3[2] * float(b3 & 0x30u) + v3[3] * float(b3 & 0xc0u);
            sumf[r] += (float)bsc[r] * (acc - sumy);
        }
    }

    for (int r = 0; r < NR0; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

template [[host_name("mul_mv_pq2_soa_qdot_r4_s2")]] kernel void mul_mv_pq2_soa_qdot<4, 2>(device const uint *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_pq2_soa_qdot_r8_s2")]] kernel void mul_mv_pq2_soa_qdot<8, 2>(device const uint *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);

// ---------------------------------------------------------------------------
// 5. PTQ1_0-SoA (1.75 bpw = 5.93 GB!) with Pre-Staged Collapse Coefs
//    Same 28-byte math per 128 weights, stored cleanly in SoA:
//      w_qs:  uint8_t[tile][nb][NR0 * 24] (or 26 bytes -> uint8_t[24]+uint8_t[2])
//      Actually: 26 bytes/block -> 8 lanes per block:
//        lane it=0..7 owns 3 qs bytes + 1 qh byte (shared across pair it&1)!
//        If we store per (tile, nb) -> qs_packed[NR0 * 26] (aligned to 28B or separate scales!):
//        Look: pack 26 bytes as:
//          bytes 0..23 (24B = 6 uint32) + qh 2B + scale 2B = 28B per block,
//          OR separate w_trits (26B * NR0) and w_scales (2B * NR0)!
//        Wait: if NR0 = 4, 4 * 26 = 104 bytes (8-byte aligned!).
//        If NR0 = 8, 8 * 26 = 208 bytes (16-byte aligned!!)!
//        Even cleaner: store 3 bytes per lane? No: 26B = 13 uint16!
//        Let's match PrismML's byte-owning order so every lane reads contiguous bytes,
//        OR store [tile][nb][it=0..7][r=0..NR0-1] so all lanes in a block read coalesced!
//        Wait: let's test the exact byte-owning layout with pre-staged coefs!
//        Stride per g128 in coef buffer: 16 floats per thread `it=0..7` + 1 sumy per thread = 17 floats * 8 = 136 floats!
// ---------------------------------------------------------------------------
kernel void prestage_ptq1_coef(
    device const float * src1 [[buffer(0)]],
    device       float * coef [[buffer(1)]], // 136 floats per 128-block
    constant     uint  & K    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint g = gid; // 0 .. (K/128)*8 - 1
    uint ib = g >> 3;
    uint it = g & 7u;
    if (ib * 128u >= K) return;

    device const float * yb = src1 + ib * 128u;
    device float * out = coef + ib * 136u + it * 17u;

    float sumy = 0.0f;
    for (short k = 0; k < 2; k++) {
        const short m = 2 * (short)it + k;
        float y[5];
        for (short n = 0; n < 5; n++) {
            y[n] = yb[n * 16 + m];
            sumy += y[n];
        }
        for (short n = 0; n < 4; n++) {
            out[5 * k + n] = y[n] - 3.0f * y[n + 1];
        }
        out[5 * k + 4] = y[4];
    }
    {
        float y[5];
        for (short n = 0; n < 5; n++) {
            y[n] = yb[80 + n * 8 + it];
            sumy += y[n];
        }
        for (short n = 0; n < 4; n++) {
            out[10 + n] = y[n] - 3.0f * y[n + 1];
        }
        out[14] = y[4];
    }
    {
        const float v = yb[120 + it];
        out[15] = v;
        sumy += v;
    }
    out[16] = sumy;
}

struct block_ptq1_0 {
    uint8_t qs[24];
    uint8_t qh[2];
    half    d;
};

template<int NR0, int NSG>
kernel void mul_mv_ptq1_coef(
    device const char  * src0 [[buffer(0)]],
    device const float * coef [[buffer(1)]],
    device       float * dst  [[buffer(2)]],
    constant     uint2 & dims [[buffer(3)]], // K, N
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint first_row = (tgpig.x * NSG + sgitg) * NR0;
    if (first_row >= N) return;

    const uint row_stride = nb * sizeof(block_ptq1_0);
    device const block_ptq1_0 * ax[NR0];
    for (int r = 0; r < NR0; r++) {
        uint row = min(first_row + (uint)r, N - 1u);
        ax[r] = (device const block_ptq1_0 *)(src0 + (uint64_t)row * row_stride);
    }

    const ushort ix = tiisg >> 3; // 0..3
    const ushort it = tiisg & 7u; // 0..7
    const float pow3f[4] = {1.0f, 3.0f, 9.0f, 27.0f};
    const float p0 = pow3f[it >> 1];

    float sumf[NR0] = {0.0f};

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float * cp = coef + ib * 136u + it * 17u;
        float yl[17];
        for (int i = 0; i < 17; i++) yl[i] = cp[i];

        for (int r = 0; r < NR0; r++) {
            device const block_ptq1_0 * qb = ax[r] + ib;
            float acc = 0.0f;
            {
                const float u = (float)qb->qs[2 * it + 0] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[0] + floor(  9.0f * u) * yl[1] +
                       floor( 27.0f * u) * yl[2] + floor( 81.0f * u) * yl[3] +
                       floor(243.0f * u) * yl[4];
            }
            {
                const float u = (float)qb->qs[2 * it + 1] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[5] + floor(  9.0f * u) * yl[6] +
                       floor( 27.0f * u) * yl[7] + floor( 81.0f * u) * yl[8] +
                       floor(243.0f * u) * yl[9];
            }
            {
                const float u = (float)qb->qs[16 + it] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[10] + floor(  9.0f * u) * yl[11] +
                       floor( 27.0f * u) * yl[12] + floor( 81.0f * u) * yl[13] +
                       floor(243.0f * u) * yl[14];
            }
            {
                const float u = (float)qb->qh[it & 1] * (1.0f / 256.0f);
                acc += (floor(3.0f * p0 * u) - 3.0f * floor(p0 * u)) * yl[15];
            }
            sumf[r] += (acc - yl[16]) * (float)qb->d;
        }
    }

    for (int r = 0; r < NR0; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

template [[host_name("mul_mv_ptq1_coef_r5_s1")]] kernel void mul_mv_ptq1_coef<5, 1>(device const char *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_ptq1_coef_r4_s2")]] kernel void mul_mv_ptq1_coef<4, 2>(device const char *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_ptq1_coef_r8_s1")]] kernel void mul_mv_ptq1_coef<8, 1>(device const char *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);

// ---------------------------------------------------------------------------
// 6. PTQ1_0-SoA Packed-Bytes (1.75 bpw = 28B/128w, 4-byte coalesced across 8 lanes!)
//    Pack each row's 3 qs bytes + 1 byte holding its qh nibble/byte into ONE uint32 per lane!
//    Wait: if lane it=0..7 each gets ONE uint32 word containing:
//      byte0 = qs[2*it], byte1 = qs[2*it+1], byte2 = qs[16+it], byte3 = qh[it&1]!
//    Wait: qh[0] and qh[1] are duplicated across 4 lanes -> 32 bytes/128w = 2.0 bpw.
//    Instead, keep 26 bytes + 2B scale = 28 bytes/128w (1.75 bpw!!), arranged as
//    row-tile of NR0=4 (112 bytes = 7 x uint4 per block) OR separate:
//      qs_3b: NR0 * 24 bytes (uint8_t) + qh: NR0 * 2 bytes + scales: NR0 * 2 bytes
//    Wait: 24 bytes per row = 6 x uint32! For NR0 = 4: 4 * 24 = 96 bytes = 24 uint32 = 6 uint4!
//    Let's pack (row_tile of 4, block ib):
//      w_qs: uint8_t[3 * 8 * NR0] -> laid out so [lane it][r=0..3][byte0..2] or uchar4?
//      Wait: if each row has 24 qs bytes = 6 uint32, reading 3 uint8 bytes individually vs reading
//      ONE uchar3 / uint32: if we store (qs[2*it], qs[2*it+1], qs[16+it], 0) it's 2.0 bpw;
//      if we store 24 bytes per row interleaved [it=0..7][r=0..3][3 bytes] -> 12 bytes/lane across 4 rows!
//      Or 10 trits per uint16 (2 trits/byte? No, 3^10=59049 < 65536!):
//      WAIT A SECOND! 128 weights = 12 * 10 + 8 = 12 uint16 (24B) + 1 uint16 (8 trits, 3^8=6561) = 26B!
//      Let's benchmark row-tiled PTQ1_0 (1.75 bpw) with uint16/uint8 coalesced reads vs block_ptq1_0!
// ---------------------------------------------------------------------------
template<int NR0, int NSG>
kernel void mul_mv_ptq1_soa_coef(
    device const uint8_t * w_qs     [[buffer(0)]], // per (tile, ib): 24 * NR0 bytes: [r][24B]
    device const uint8_t * w_qh     [[buffer(1)]], // per (tile, ib): 2 * NR0 bytes
    device const half    * w_scales [[buffer(2)]], // per (tile, ib): NR0 halfs
    device const float   * coef     [[buffer(3)]],
    device       float   * dst      [[buffer(4)]],
    constant     uint2   & dims     [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    const uint K = dims.x;
    const uint N = dims.y;
    const uint nb = K / 128u;
    const uint sg_idx = tgpig.x * NSG + sgitg;
    const uint first_row = sg_idx * NR0;
    if (first_row >= N) return;

    const ushort ix = tiisg >> 3;
    const ushort it = tiisg & 7u;
    const float pow3f[4] = {1.0f, 3.0f, 9.0f, 27.0f};
    const float p0 = pow3f[it >> 1];

    device const uint8_t * t_qs = w_qs + (uint64_t)sg_idx * nb * (NR0 * 24u);
    device const uint8_t * t_qh = w_qh + (uint64_t)sg_idx * nb * (NR0 * 2u);
    device const half    * t_sc = w_scales + (uint64_t)sg_idx * nb * NR0;

    float sumf[NR0] = {0.0f};

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const float * cp = coef + ib * 136u + it * 17u;
        float yl[17];
        for (int i = 0; i < 17; i++) yl[i] = cp[i];

        device const uint8_t * bqs = t_qs + (uint64_t)ib * (NR0 * 24u);
        device const uint8_t * bqh = t_qh + (uint64_t)ib * (NR0 * 2u);
        device const half    * bsc = t_sc + (uint64_t)ib * NR0;

        for (int r = 0; r < NR0; r++) {
            device const uint8_t * rq = bqs + r * 24;
            float acc = 0.0f;
            {
                const float u = (float)rq[2 * it + 0] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[0] + floor(  9.0f * u) * yl[1] +
                       floor( 27.0f * u) * yl[2] + floor( 81.0f * u) * yl[3] +
                       floor(243.0f * u) * yl[4];
            }
            {
                const float u = (float)rq[2 * it + 1] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[5] + floor(  9.0f * u) * yl[6] +
                       floor( 27.0f * u) * yl[7] + floor( 81.0f * u) * yl[8] +
                       floor(243.0f * u) * yl[9];
            }
            {
                const float u = (float)rq[16 + it] * (1.0f / 256.0f);
                acc += floor(  3.0f * u) * yl[10] + floor(  9.0f * u) * yl[11] +
                       floor( 27.0f * u) * yl[12] + floor( 81.0f * u) * yl[13] +
                       floor(243.0f * u) * yl[14];
            }
            {
                const float u = (float)bqh[r * 2 + (it & 1)] * (1.0f / 256.0f);
                acc += (floor(3.0f * p0 * u) - 3.0f * floor(p0 * u)) * yl[15];
            }
            sumf[r] += (acc - yl[16]) * (float)bsc[r];
        }
    }

    for (int r = 0; r < NR0; r++) {
        float tot = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + (uint)r < N) {
            dst[first_row + (uint)r] = tot;
        }
    }
}

template [[host_name("mul_mv_ptq1_soa_coef_r4_s2")]] kernel void mul_mv_ptq1_soa_coef<4, 2>(device const uint8_t *, device const uint8_t *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
template [[host_name("mul_mv_ptq1_soa_coef_r8_s1")]] kernel void mul_mv_ptq1_soa_coef<8, 1>(device const uint8_t *, device const uint8_t *, device const half *, device const float *, device float *, constant uint2 &, uint3, ushort, ushort);
