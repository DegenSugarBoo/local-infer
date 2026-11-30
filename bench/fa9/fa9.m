// 9B prefill flash-attention microbench. Usage: fa9 <prelude.h> <kernels_mvp.metal> <variants.metal>
// env: VARS="name:rows_per_tg:threads,..." DEPTH (start_pos, default 8192), MROWS (default 256)
// Reference = production attn_gqa_flash_prefill_gated_rb2 (16 rows/TG, GQA*64 threads).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  @autoreleasepool {
    NSMutableString *src = [NSMutableString new];
    for (int i = 1; i <= 3; i++) [src appendString:[NSString stringWithContentsOfFile:@(argv[i]) encoding:NSUTF8StringEncoding error:nil]];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new]; opt.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t NH = 16, NKV = 4, D = 256, QD = NH * D;
    uint32_t M = getenv("MROWS") ? atoi(getenv("MROWS")) : 256;
    uint32_t SP = getenv("DEPTH") ? atoi(getenv("DEPTH")) : 8192;
    uint32_t T = SP + M;
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    NSString *vlist = [NSString stringWithUTF8String:getenv("VARS") ?: ""];
    NSMutableArray *names = [NSMutableArray arrayWithObject:@"attn_gqa_flash_prefill_gated_rb2:16:256"];
    for (NSString *v in [vlist componentsSeparatedByString:@","]) if (v.length) [names addObject:v];
    id<MTLBuffer> bq = [dev newBufferWithLength:(size_t)M * QD * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bg = [dev newBufferWithLength:(size_t)M * QD * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithLength:(size_t)T * NKV * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithLength:(size_t)T * NKV * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bref = [dev newBufferWithLength:(size_t)M * QD * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bout = [dev newBufferWithLength:(size_t)M * QD * 4 options:MTLResourceStorageModeShared];
    srand(7);
    float *qp = bq.contents, *gp = bg.contents;
    for (size_t i = 0; i < (size_t)M * QD; i++) { qp[i] = 4.0f * (rand() / (float)RAND_MAX) - 2.0f; gp[i] = 2.0f * (rand() / (float)RAND_MAX) - 1.0f; }
    __fp16 *kp = bk.contents, *vp = bv.contents;
    for (size_t i = 0; i < (size_t)T * NKV * D; i++) { kp[i] = (__fp16)(4.0f * (rand() / (float)RAND_MAX) - 2.0f); vp[i] = (__fp16)(2.0f * (rand() / (float)RAND_MAX) - 1.0f); }
    // useful flops: causal, per head, row r sees SP + r + 1 keys; QK + PV = 4*D flops per (row,key)
    double flop = 0; for (uint32_t r = 0; r < M; r++) flop += 4.0 * D * (SP + r + 1); flop *= NH;
    for (int v = 0; v < (int)names.count; v++) {
      NSArray *p = [names[v] componentsSeparatedByString:@":"];
      id<MTLFunction> f = [lib newFunctionWithName:p[0]];
      if (!f) { fprintf(stderr, "missing %s\n", [p[0] UTF8String]); return 1; }
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!ps) { fprintf(stderr, "pso %s: %s\n", [p[0] UTF8String], err.localizedDescription.UTF8String); continue; }
      uint32_t rows = [p[1] intValue], thr = [p[2] intValue]; fprintf(stderr, "  %s maxThreads %lu\n", [p[0] UTF8String], (unsigned long)ps.maxTotalThreadsPerThreadgroup);
      id<MTLBuffer> out = v == 0 ? bref : bout;
      memset(out.contents, 0, (size_t)M * QD * 4);
      double best = 1e30;
      for (int trial = 0; trial < reps; trial++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:bq offset:0 atIndex:0]; [e setBuffer:bg offset:0 atIndex:1];
        [e setBuffer:bk offset:0 atIndex:2]; [e setBuffer:bv offset:0 atIndex:3];
        [e setBuffer:out offset:0 atIndex:4];
        [e setBytes:&SP length:4 atIndex:5]; [e setBytes:&M length:4 atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(NKV, (M + rows - 1) / rows, 1) threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        if (ms < best) best = ms;
      }
      double maxd = 0, maxr = 0;
      if (v > 0) { float *a = bref.contents, *b = bout.contents;
        for (size_t i = 0; i < (size_t)M * QD; i++) { double d = fabs(a[i] - b[i]); if (d > maxd) maxd = d; if (fabs(a[i]) > maxr) maxr = fabs(a[i]); } }
      printf("d=%u m=%u %-40s %8.3f ms  %5.2f TFLOPS  %.3f ms/row  maxdiff %.2e (|ref| %.2f)\n", SP, M, [p[0] UTF8String], best, flop / best / 1e9, best / M, maxd, maxr);
    }
  }
  return 0;
}
