// 9B prefill GEMM microbench. Usage: mm9 <prelude.h> <kernels_mvp.metal> <variants.metal> [reps]
// Reference = production mm_pq2_n128_k32 (BM 64). All runs use M=128 token rows.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
typedef struct { const char *name; uint32_t K, N; } Shape;
typedef struct { const char *name; uint32_t bm, bn, threads; } Var;
int main(int argc, char **argv) {
  @autoreleasepool {
    int reps = argc > 4 ? atoi(argv[4]) : 20;
    NSMutableString *src = [NSMutableString new];
    for (int i = 1; i <= 3; i++) [src appendString:[NSString stringWithContentsOfFile:@(argv[i]) encoding:NSUTF8StringEncoding error:nil]];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new]; opt.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t M = getenv("MROWS") ? atoi(getenv("MROWS")) : 128;
    Shape shapes[] = {{"gate/up 4096->12288", 4096, 12288}, {"down 12288->4096", 12288, 4096},
                      {"qkv 4096->8192", 4096, 8192}, {"out 4096->4096", 4096, 4096}};
    NSString *vlist = [NSString stringWithUTF8String:getenv("VARS") ?: ""];
    NSMutableArray *names = [NSMutableArray arrayWithObject:@"mm_pq2_n128_k32:64:128:256"];
    for (NSString *v in [vlist componentsSeparatedByString:@","]) if (v.length) [names addObject:v];
    int nvar = (int)names.count; Var vars[32]; id<MTLComputePipelineState> ps[32];
    for (int v = 0; v < nvar; v++) {
      NSArray *p = [names[v] componentsSeparatedByString:@":"];
      vars[v].name = strdup([p[0] UTF8String]); vars[v].bm = [p[1] intValue]; vars[v].bn = [p[2] intValue]; vars[v].threads = [p[3] intValue];
      id<MTLFunction> f = [lib newFunctionWithName:p[0]];
      if (!f) { fprintf(stderr, "missing %s\n", vars[v].name); return 1; }
      ps[v] = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!ps[v]) { fprintf(stderr, "pso %s: %s\n", vars[v].name, err.localizedDescription.UTF8String); return 1; }
    }
    srand(1234);
    double tot[32] = {0};
    for (int si = 0; si < 4; si++) {
      Shape s = shapes[si];
      size_t qs_bytes = (size_t)s.N * s.K / 4, sc_bytes = (size_t)s.N * s.K / 128 * 2;
      id<MTLBuffer> bq = [dev newBufferWithLength:qs_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> bs = [dev newBufferWithLength:sc_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)M * s.K * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bxh = [dev newBufferWithLength:(size_t)M * s.K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bref = [dev newBufferWithLength:(size_t)M * s.N * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bout = [dev newBufferWithLength:(size_t)M * s.N * 4 options:MTLResourceStorageModeShared];
      uint32_t *qw = bq.contents;
      for (size_t i = 0; i < qs_bytes / 4; i++) { uint32_t w = 0; for (int f = 0; f < 16; f++) w |= (uint32_t)(rand() % 3) << (2 * f); qw[i] = w; }
      __fp16 *sc = bs.contents;
      for (size_t i = 0; i < sc_bytes / 2; i++) sc[i] = (__fp16)(0.01f + 0.04f * (rand() / (float)RAND_MAX));
      float *x = bx.contents;
      for (size_t i = 0; i < (size_t)M * s.K; i++) x[i] = 2.0f * (rand() / (float)RAND_MAX) - 1.0f;
      { __fp16 *xh = bxh.contents; for (size_t i = 0; i < (size_t)M * s.K; i++) xh[i] = (__fp16)x[i]; }
      uint32_t dims[3] = {s.K, s.N, M};
      double flop = 2.0 * M * s.K * s.N;
      for (int v = 0; v < nvar; v++) {
        id<MTLBuffer> out = v == 0 ? bref : bout;
        memset(out.contents, 0, (size_t)M * s.N * 4);
        double best = 1e30;
        for (int trial = 0; trial < 5; trial++) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:ps[v]];
          [e setBuffer:bq offset:0 atIndex:0]; [e setBuffer:bs offset:0 atIndex:1];
          [e setBuffer:(vars[v].name[0] == 'h' ? bxh : bx) offset:0 atIndex:2]; [e setBuffer:out offset:0 atIndex:3];
          [e setBytes:dims length:12 atIndex:4];
          for (int r = 0; r < reps; r++)
            [e dispatchThreadgroups:MTLSizeMake(s.N / vars[v].bn, M / vars[v].bm, 1) threadsPerThreadgroup:MTLSizeMake(vars[v].threads, 1, 1)];
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
          if (ms < best) best = ms;
        }
        tot[v] += best;
        double maxd = 0, maxr = 0;
        if (v > 0) { float *a = bref.contents, *b = bout.contents;
          for (size_t i = 0; i < (size_t)M * s.N; i++) { double d = fabs(a[i] - b[i]); if (d > maxd) maxd = d; if (fabs(a[i]) > maxr) maxr = fabs(a[i]); } }
        printf("%-22s %-26s %7.3f ms  %5.2f TFLOPS  maxdiff %.2e (|ref| %.1f)\n", s.name, vars[v].name, best, flop / best / 1e9, maxd, maxr);
      }
    }
    // weighted per-chunk estimate: per 128 tokens, 32 layers FFN (gate+up+down), 24 qkv+z(out-shape)+out, 8 attn ~ q(qkv-shape)+o
    for (int v = 0; v < nvar; v++) printf("SUM %-26s %7.3f ms\n", vars[v].name, tot[v]);
  }
  return 0;
}
