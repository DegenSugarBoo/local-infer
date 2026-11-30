// Prefill matmul microbench: baseline mul_mm_pq2_vt8_f32 (BM=64) vs variants on real layer shapes.
// Usage: mm_bench <kernels_mvp.metal> <variants.metal> [reps]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
typedef struct { const char *name; uint32_t K, N; } Shape;
typedef struct { const char *name; uint32_t bn, threads; } Var;

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: mm_bench kernels.metal variants.metal [reps]\n"); return 1; }
    int reps = argc > 3 ? atoi(argv[3]) : 20;
    NSString *src = [[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil]
                     stringByAppendingString:[NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:nil]];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t M = 64;
    Shape shapes[] = {{"ffn_gate/up 5120->17408", 5120, 17408}, {"ffn_down 17408->5120", 17408, 5120},
                      {"gdn_qkv 5120->10240", 5120, 10240}, {"ssm_out 6144->5120", 6144, 5120}};
    Var vars[] = {{"mul_mm_pq2_vt8_f32", 64, 128}, {"v_n64_k32", 64, 128}, {"v_n64_k64", 64, 128},
                  {"v_n128_k32", 128, 256}, {"g_4x8_2x2", 128, 128}, {"g_8x4_1x4", 128, 128},
                  {"g_8x8_1x2", 128, 64}, {"g_4x8_2x1", 64, 64}, {"g_8x4_1x2", 64, 64}};
    int nvar = sizeof(vars) / sizeof(vars[0]);
    id<MTLComputePipelineState> ps[16];
    for (int v = 0; v < nvar; v++) {
      id<MTLFunction> f = [lib newFunctionWithName:@(vars[v].name)];
      if (!f) { fprintf(stderr, "missing %s\n", vars[v].name); return 1; }
      ps[v] = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!ps[v]) { fprintf(stderr, "pso %s: %s\n", vars[v].name, err.localizedDescription.UTF8String); return 1; }
    }
    srand(1234);
    for (int si = 0; si < 4; si++) {
      Shape s = shapes[si];
      size_t qs_bytes = (size_t)s.N * s.K / 4, sc_bytes = (size_t)s.N * s.K / 128 * 2;
      id<MTLBuffer> bq = [dev newBufferWithLength:qs_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> bs = [dev newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)M * s.K * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bref = [dev newBufferWithLength:(size_t)M * s.N * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bout = [dev newBufferWithLength:(size_t)M * s.N * 4 options:MTLResourceStorageModeShared];
      uint32_t *qw = bq.contents;
      for (size_t i = 0; i < qs_bytes / 4; i++) { uint32_t w = 0; for (int f = 0; f < 16; f++) w |= (uint32_t)(rand() % 3) << (2 * f); qw[i] = w; }
      __fp16 *sc = bs.contents;
      for (size_t i = 0; i < sc_bytes / 2; i++) sc[i] = (__fp16)(0.01f + 0.04f * (rand() / (float)RAND_MAX));
      float *x = bx.contents;
      for (size_t i = 0; i < (size_t)M * s.K; i++) x[i] = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
      uint32_t dims[3] = {s.K, s.N, M};
      double flop = 2.0 * M * s.K * s.N;
      for (int v = 0; v < nvar; v++) {
        id<MTLBuffer> out = v == 0 ? bref : bout;
        memset(out.contents, 0, (size_t)M * s.N * 4);
        double best = 1e30;
        for (int trial = 0; trial < 3; trial++) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:ps[v]];
          [e setBuffer:bq offset:0 atIndex:0]; [e setBuffer:bs offset:0 atIndex:1];
          [e setBuffer:bx offset:0 atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
          [e setBytes:dims length:12 atIndex:4];
          for (int r = 0; r < reps; r++)
            [e dispatchThreadgroups:MTLSizeMake(s.N / vars[v].bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(vars[v].threads, 1, 1)];
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
          if (ms < best) best = ms;
        }
        double maxd = 0, maxr = 0;
        if (v > 0) {
          float *a = bref.contents, *b = bout.contents;
          for (size_t i = 0; i < (size_t)M * s.N; i++) { double d = fabs(a[i] - b[i]); if (d > maxd) maxd = d; if (fabs(a[i]) > maxr) maxr = fabs(a[i]); }
        }
        printf("%-26s %-20s %7.3f ms  %5.2f TFLOPS  %s maxdiff %.2e (|ref| %.1f)\n", s.name, vars[v].name, best,
               flop / best / 1e9, v == 0 ? "ref " : "", maxd, maxr);
      }
    }
  }
  return 0;
}
