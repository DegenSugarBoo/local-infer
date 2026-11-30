// Peak arithmetic throughput on this GPU: scalar FMA (float/half) and simdgroup 8x8 matrix MMA
// (float, half, half-in/float-accumulate), from registers and from threadgroup memory.
// Build: bench/mma/build.sh   Run: bench/run_safe.sh --need-gb 1 --timeout 120 -- bench/mma/mma_bench
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

static NSString *src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
constant uint ITERS [[function_constant(0)]];

// 8 independent float4/half4 FMA chains per thread: 64 flops per iteration.
#define FMA_KERNEL(NAME, T4) \
kernel void NAME(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { \
  T4 a[8]; T4 m = T4(1.0001h); T4 b = T4(0.0001h); \
  for (int i = 0; i < 8; i++) a[i] = T4(float(tid & 7) * 0.001f + i); \
  for (uint it = 0; it < ITERS; it++) { \
    _Pragma("unroll") for (int i = 0; i < 8; i++) a[i] = fma(a[i], m, b); \
  } \
  T4 s = 0; for (int i = 0; i < 8; i++) s += a[i]; \
  out[tid] = float(s.x + s.y + s.z + s.w); }
FMA_KERNEL(fma_f32, float4)
FMA_KERNEL(fma_f16, half4)

// Register-only MMA: 4 independent accumulators per simdgroup, 1024 flops per MMA.
#define MMA_REG(NAME, TA, TC) \
kernel void NAME(device float *out [[buffer(0)]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  simdgroup_matrix<TA, 8, 8> a = simdgroup_matrix<TA, 8, 8>(TA(0.01h)); \
  simdgroup_matrix<TA, 8, 8> b = simdgroup_matrix<TA, 8, 8>(TA(0.02h)); \
  simdgroup_matrix<TC, 8, 8> c0 = simdgroup_matrix<TC, 8, 8>(TC(0)), c1 = c0, c2 = c0, c3 = c0; \
  for (uint it = 0; it < ITERS; it++) { \
    simdgroup_multiply_accumulate(c0, a, b, c0); simdgroup_multiply_accumulate(c1, a, b, c1); \
    simdgroup_multiply_accumulate(c2, a, b, c2); simdgroup_multiply_accumulate(c3, a, b, c3); } \
  threadgroup TC tmp[4][64]; \
  threadgroup TC t1[4][64], t2[4][64], t3[4][64]; \
  simdgroup_store(c0, &tmp[sg][0], 8); simdgroup_store(c1, &t1[sg][0], 8); \
  simdgroup_store(c2, &t2[sg][0], 8); simdgroup_store(c3, &t3[sg][0], 8); \
  out[tgid * 128 + sg * 32 + lane] = float(tmp[sg][lane]) + float(t1[sg][lane]) + float(t2[sg][lane]) + float(t3[sg][lane]); }
MMA_REG(mma_f32, float, float)
MMA_REG(mma_f16, half, half)
MMA_REG(mma_mix, half, float)

// Matmul-shaped: each MMA loads A and B tiles from threadgroup memory (as a real kernel does).
#define MMA_TG(NAME, TA, TC) \
kernel void NAME(device float *out [[buffer(0)]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
                 uint ltid [[thread_index_in_threadgroup]]) { \
  threadgroup TA ta[8 * 64], tb[8 * 64]; \
  for (uint i = ltid; i < 512; i += 128) { ta[i] = TA(float(i & 15) * 0.01f); tb[i] = TA(float(i & 7) * 0.02f); } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  simdgroup_matrix<TC, 8, 8> c0 = simdgroup_matrix<TC, 8, 8>(TC(0)), c1 = c0, c2 = c0, c3 = c0; \
  simdgroup_matrix<TA, 8, 8> a, b0, b1; \
  for (uint it = 0; it < ITERS; it++) { \
    uint k = it & 7; \
    simdgroup_load(a, &ta[k * 64], 8); simdgroup_load(b0, &tb[k * 64], 8); simdgroup_load(b1, &tb[((k + 1) & 7) * 64], 8); \
    simdgroup_multiply_accumulate(c0, a, b0, c0); simdgroup_multiply_accumulate(c1, a, b1, c1); \
    simdgroup_load(a, &ta[((k + 3) & 7) * 64], 8); \
    simdgroup_multiply_accumulate(c2, a, b0, c2); simdgroup_multiply_accumulate(c3, a, b1, c3); } \
  threadgroup TC tmp[4][64]; \
  threadgroup TC t1[4][64], t2[4][64], t3[4][64]; \
  simdgroup_store(c0, &tmp[sg][0], 8); simdgroup_store(c1, &t1[sg][0], 8); \
  simdgroup_store(c2, &t2[sg][0], 8); simdgroup_store(c3, &t3[sg][0], 8); \
  out[tgid * 128 + sg * 32 + lane] = float(tmp[sg][lane]) + float(t1[sg][lane]) + float(t2[sg][lane]) + float(t3[sg][lane]); }
MMA_TG(mmatg_f32, float, float)
MMA_TG(mmatg_f16, half, half)
MMA_TG(mmatg_mix, half, float)
)MSL";

int main(void) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { NSLog(@"compile: %@", err); return 1; }
    const uint32_t iters = 4096;
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&iters type:MTLDataTypeUInt atIndex:0];
    const uint32_t n_tg = 10 * 64;  // many threadgroups per GPU core
    id<MTLBuffer> out = [dev newBufferWithLength:n_tg * 256 * 4 options:MTLResourceStorageModeShared];
    struct { const char *name; double flops_per_tg; } ks[] = {
      {"fma_f32", 128.0 * 64 * iters}, {"fma_f16", 128.0 * 64 * iters},
      {"mma_f32", 4.0 * 4 * 1024 * iters}, {"mma_f16", 4.0 * 4 * 1024 * iters}, {"mma_mix", 4.0 * 4 * 1024 * iters},
      {"mmatg_f32", 4.0 * 4 * 1024 * iters}, {"mmatg_f16", 4.0 * 4 * 1024 * iters}, {"mmatg_mix", 4.0 * 4 * 1024 * iters},
    };
    printf("%s\n", [[dev name] UTF8String]);
    for (size_t k = 0; k < sizeof ks / sizeof ks[0]; k++) {
      id<MTLFunction> f = [lib newFunctionWithName:@(ks[k].name) constantValues:fc error:&err];
      id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
      if (!p) { printf("%-10s FAILED %s\n", ks[k].name, [[err description] UTF8String]); continue; }
      double best = 1e30;
      for (int r = 0; r < 6; r++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t = cb.GPUEndTime - cb.GPUStartTime;
        if (r > 0 && t < best) best = t;
      }
      printf("%-10s %7.2f TFLOPS  (%.2f ms)\n", ks[k].name, ks[k].flops_per_tg * n_tg / best / 1e12, best * 1e3);
    }
  }
  return 0;
}
