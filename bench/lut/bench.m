// Ternary matmul microbenchmark: PQ2-vt8 baseline kernels vs LUT kernels.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include "bench_common.h"
#if __has_include("pack_lut_tg.h")
#include "pack_lut_tg.h"
#define HAVE_TG 1
#endif
#if __has_include("pack_lut_shfl.h")
#include "pack_lut_shfl.h"
#define HAVE_SHFL 1
#endif

#if __has_include("pack_lut_vt8.h")
#include "pack_lut_vt8.h"
#define HAVE_VT8 1
#endif
#include "pack_q16.h"  // Q16 base-3 packing (packset 3), kernels in q16.metal

#define COPIES 8
static id<MTLBuffer> W[4][COPIES], S[4][COPIES];
enum { K_MV1, K_T3, K_T4, K_MM, K_LUT, K_Q, K_T4K };  // K_T4K: tg = simdgroups per TG (32 x tg threads)

typedef struct {
    NSString *name; int kind; int packset; uint32_t mpad, tg, nptg; // for lut
    id<MTLComputePipelineState> pso; int mmTile;
} Kern;

typedef struct { void *w; size_t wb; void *s; size_t sb; } PackSet;

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd64(void) { // splitmix64
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double urand(void) { return (rnd64() >> 11) * (1.0 / 9007199254740992.0); }

static void pack_baseline(const int8_t *t, const uint16_t *s, int N, int K, PackSet *ps) {
    int nb = K / 128, nt = N / 8;
    size_t nq = (size_t)nt * nb * 64, ns = (size_t)nt * nb * 8;
    uint32_t *qs = calloc(nq, 4); uint16_t *sc = calloc(ns, 2);
    for (int n = 0; n < N; n++) {
        int tile = n / 8, rr = n % 8;
        for (int ib = 0; ib < nb; ib++) {
            sc[((size_t)tile * nb + ib) * 8 + rr] = s[(size_t)n * nb + ib];
            for (int it = 0; it < 8; it++) {
                uint32_t w = 0;
                for (int p = 0; p < 8; p++) {
                    int k = ib * 128 + it * 16 + 2 * p;
                    uint32_t lo = (uint32_t)(t[(size_t)n * K + k] + 1), hi = (uint32_t)(t[(size_t)n * K + k + 1] + 1);
                    w |= (lo << (2 * p)) | (hi << (16 + 2 * p));
                }
                qs[(((size_t)tile * nb + ib) * 8 + it) * 8 + rr] = w;
            }
        }
    }
    ps->w = qs; ps->wb = nq * 4; ps->s = sc; ps->sb = ns * 2;
}

static int cmpd(const void *a, const void *b) { double x = *(double*)a, y = *(double*)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
  @autoreleasepool {
    int N = 17408, K = 5120; int reps = 32; int Ms[] = {1,3,4,8,16,32}; int nM = 6; NSString *only = nil;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--down")) { N = 5120; K = 17408; }
        else if (!strcmp(argv[i], "--nk") && i + 2 < argc) { N = atoi(argv[++i]); K = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = @(argv[++i]);
        else if (!strcmp(argv[i], "--m") && i + 1 < argc) {
            nM = 0; char *p = strtok(argv[++i], ","); while (p) { Ms[nM++] = atoi(p); p = strtok(NULL, ","); }
        } else { fprintf(stderr, "usage: bench [--down] [--m 1,3,8] [--reps R] [--only substr]\n"); return 1; }
    }
    int nb = K / 128, MAXM = 0; for (int i = 0; i < nM; i++) if (Ms[i] > MAXM) MAXM = Ms[i];
    printf("shape N=%d K=%d (%s)\n", N, K, K > N ? "down" : "gate/up");

    // ---- data
    int8_t *t = malloc((size_t)N * K); uint16_t *sh = malloc((size_t)N * nb * 2);
    for (size_t i = 0; i < (size_t)N * K; i++) t[i] = (int8_t)(rnd64() % 3) - 1;
    for (size_t i = 0; i < (size_t)N * nb; i++) { _Float16 h = (_Float16)(0.01 + 0.02 * urand()); memcpy(&sh[i], &h, 2); }
    float *x = malloc((size_t)MAXM * K * 4);
    for (size_t i = 0; i < (size_t)MAXM * K; i++) {
        double u1 = urand() + 1e-300, u2 = urand();
        x[i] = (float)(_Float16)(sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2));
    }
    // ---- CPU reference for MAXM rows
    double *ref = malloc((size_t)MAXM * N * 8);
    dispatch_apply(N, dispatch_get_global_queue(0, 0), ^(size_t n) {
        for (int m = 0; m < MAXM; m++) {
            double acc = 0;
            for (int b = 0; b < nb; b++) {
                double bs = 0; const int8_t *tr = t + n * K + b * 128; const float *xr = x + (size_t)m * K + b * 128;
                for (int j = 0; j < 128; j++) bs += (double)tr[j] * (double)xr[j];
                _Float16 h; memcpy(&h, &sh[n * nb + b], 2);
                acc += (double)(float)h * bs;
            }
            ref[(size_t)m * N + n] = acc;
        }
    });

    // ---- packing
    PackSet packs[4]; memset(packs, 0, sizeof packs);
    pack_baseline(t, sh, N, K, &packs[0]);
    NSMutableArray<NSString*> *srcs = [NSMutableArray array];
    NSString *dir = [[NSString stringWithUTF8String:__FILE__] stringByDeletingLastPathComponent];
    if (![dir hasPrefix:@"/"]) dir = [[NSFileManager defaultManager] currentDirectoryPath];
    NSMutableArray<NSString*> *files = [NSMutableArray arrayWithObjects:@"baseline.metal", @"t4b.metal", @"t4k.metal", @"t4r.metal", nil];
    Kern kerns_all[512]; int nk = 0; // pipelines filled later
    NSMutableArray<NSString*> *lutNames = [NSMutableArray array];
#define ADDLUT(PS, VARS, NV, FN, FILE) { [files addObject:FILE]; FN(t, sh, N, K, &packs[PS].w, &packs[PS].wb, &packs[PS].s, &packs[PS].sb); \
    for (int v = 0; v < NV; v++) { kerns_all[nk++] = (Kern){ @(VARS[v].name), K_LUT, PS, VARS[v].mpad, VARS[v].tg_threads, VARS[v].n_per_tg, nil, 0 }; } }
#ifdef HAVE_TG
    ADDLUT(1, LUT_TG_VARIANTS, LUT_TG_NVARIANTS, pack_lut_tg, @"lut_tg.metal")
#endif
#ifdef HAVE_SHFL
    ADDLUT(2, LUT_SHFL_VARIANTS, LUT_SHFL_NVARIANTS, pack_lut_shfl, @"lut_shfl.metal")
#endif
#ifdef HAVE_VT8
    { [files addObject:@"lut_vt8.metal"]; // reuses baseline packset 0
      for (int v = 0; v < LUT_VT8_NVARIANTS; v++) kerns_all[nk++] = (Kern){ @(LUT_VT8_VARIANTS[v].name), K_LUT, 0, LUT_VT8_VARIANTS[v].mpad, LUT_VT8_VARIANTS[v].tg_threads, LUT_VT8_VARIANTS[v].n_per_tg, nil, 0 }; }
#endif
    Kern lutK[256]; int nlut = nk; memcpy(lutK, kerns_all, sizeof(Kern) * nk);
    Kern q16K[8]; int nq16 = 0;
    { [files addObject:@"q16.metal"]; pack_q16(t, sh, N, K, &packs[3].w, &packs[3].wb, &packs[3].s, &packs[3].sb);
      for (int v = 0; v < Q16_NVARIANTS; v++) q16K[nq16++] = (Kern){ @(Q16_VARIANTS[v].name), K_Q, 3, Q16_VARIANTS[v].mpad, Q16_VARIANTS[v].tg_threads, Q16_VARIANTS[v].n_per_tg, nil, 0 }; }

    // ---- compile
    NSMutableString *src = [NSMutableString string];
    for (NSString *f in files) {
        NSError *e; NSString *s = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:f] encoding:NSUTF8StringEncoding error:&e];
        if (!s) { fprintf(stderr, "cannot read %s\n", f.UTF8String); return 1; }
        [src appendString:s]; [src appendString:@"\n"];
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    printf("device: %s\n", dev.name.UTF8String);
    MTLCompileOptions *co = [MTLCompileOptions new]; co.mathMode = MTLMathModeFast;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:co error:&err];
    if (!lib) { fprintf(stderr, "METAL COMPILE ERROR:\n%s\n", err.localizedDescription.UTF8String); return 1; }
    if (err) fprintf(stderr, "compile warnings:\n%s\n", err.localizedDescription.UTF8String);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLComputePipelineState> (^mkpso)(NSString*) = ^id<MTLComputePipelineState>(NSString *nm) {
        id<MTLFunction> f = [lib newFunctionWithName:nm];
        if (!f) { fprintf(stderr, "function %s not found\n", nm.UTF8String); return nil; }
        NSError *e = nil; id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) fprintf(stderr, "pso %s failed: %s\n", nm.UTF8String, e.localizedDescription.UTF8String);
        return p;
    };
    // weight copies
    for (int ps = 0; ps < 4; ps++) {
        if (!packs[ps].w) continue;
        for (int c = 0; c < COPIES; c++) {
            W[ps][c] = [dev newBufferWithBytes:packs[ps].w length:packs[ps].wb options:MTLResourceStorageModeShared];
            S[ps][c] = [dev newBufferWithBytes:packs[ps].s length:packs[ps].sb options:MTLResourceStorageModeShared];
        }
    }
    id<MTLBuffer> dst = [dev newBufferWithLength:(size_t)MAXM * N * 4 options:MTLResourceStorageModeShared];

    FILE *csv = fopen("results.csv", "w");
    fprintf(csv, "N,K,M,kernel,median_us,min_us,weight_GBps,TFLOPS,per_row_us,speedup_vs_best_baseline,rel_err,rel_err_vs_baseline,pass\n");
    printf("%-3s | %-28s | %9s | %9s | %8s | %7s | %9s | %7s | %9s | %9s | %s\n",
           "M", "kernel", "median_us", "min_us", "GB/s", "TFLOPS", "perrow_us", "speedup", "rel_err", "vs_base", "res");

    for (int mi = 0; mi < nM; mi++) {
        int M = Ms[mi]; int mpad = (M + 3) / 4 * 4; int tile = M <= 8 ? 8 : (M <= 16 ? 16 : 32);
        // activations
        id<MTLBuffer> xf = [dev newBufferWithBytes:x length:(size_t)M * K * 4 options:MTLResourceStorageModeShared];
        _Float16 *xh = malloc((size_t)M * K * 2), *xt = calloc((size_t)K * mpad, 2);
        for (size_t i = 0; i < (size_t)M * K; i++) xh[i] = (_Float16)x[i];
        for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) xt[(size_t)k * mpad + m] = xh[(size_t)m * K + k];
        id<MTLBuffer> xhb = [dev newBufferWithBytes:xh length:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> xtb = [dev newBufferWithBytes:xt length:(size_t)K * mpad * 2 options:MTLResourceStorageModeShared];
        free(xh); free(xt);
        // kernel list for this M
        Kern ks[200]; int n = 0;
        if (M == 1) ks[n++] = (Kern){@"mul_mv_pq2_vt8_f32", K_MV1, 0, 0, 0, 0, nil, 0};
        if (M == 3) ks[n++] = (Kern){@"mul_mv_t3_pq2_vt8_f16", K_T3, 0, 0, 0, 0, nil, 0};
        if (M == 4) ks[n++] = (Kern){@"mul_mv_t4_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
        if (M == 5) ks[n++] = (Kern){@"mul_mv_t5_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
        ks[n++] = (Kern){[NSString stringWithFormat:@"mul_mm_pq2_vt8_bm%d_f32", tile], K_MM, 0, 0, 0, 0, nil, tile};
        int nbase = n;
        if (M == 4) {
            ks[n++] = (Kern){@"mul_mv_t4b_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4c_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4s_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4p_pq2_vt8_f16", K_T4, 0, 0, 0, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4k2_pq2_vt8_f16", K_T4K, 0, 0, 2, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4k4_pq2_vt8_f16", K_T4K, 0, 0, 4, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4k8_pq2_vt8_f16", K_T4K, 0, 0, 8, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4k16_pq2_vt8_f16", K_T4K, 0, 0, 16, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4r4_pq2_vt8_f16", K_T4K, 0, 0, 2, 0, nil, 0};
            ks[n++] = (Kern){@"mul_mv_t4r8_pq2_vt8_f16", K_T4K, 0, 0, 1, 0, nil, 0};
        }
        for (int i = 0; i < nq16; i++) if ((int)q16K[i].mpad == M) ks[n++] = q16K[i];
        for (int i = 0; i < nlut; i++) {
            if ((int)lutK[i].mpad != mpad) continue;
            if (N % lutK[i].nptg) { printf("note: skip %s at M=%d: N %% n_per_tg != 0\n", lutK[i].name.UTF8String, M); continue; }
            ks[n++] = lutK[i];
        }
        double med[200], mn[200], rel[200]; BOOL ok[200]; float *outs[200];
        for (int i = 0; i < n; i++) {
            Kern *k = &ks[i]; k->pso = mkpso(k->name);
            med[i] = mn[i] = NAN; rel[i] = NAN; ok[i] = NO; outs[i] = NULL;
            if (!k->pso) continue;
            if (only && [k->name rangeOfString:only].location == NSNotFound) { k->pso = nil; continue; }
            void (^enc)(id<MTLComputeCommandEncoder>, int) = ^(id<MTLComputeCommandEncoder> e, int c) {
                [e setComputePipelineState:k->pso];
                [e setBuffer:W[k->packset][c] offset:0 atIndex:0];
                [e setBuffer:S[k->packset][c] offset:0 atIndex:1];
                [e setBuffer:dst offset:0 atIndex:3];
                uint32_t d2[2] = {(uint32_t)K, (uint32_t)N}, d3[3] = {(uint32_t)K, (uint32_t)N, (uint32_t)M};
                uint32_t d4[4] = {(uint32_t)K, (uint32_t)N, (uint32_t)M, (uint32_t)mpad};
                switch (k->kind) {
                case K_MV1: [e setBuffer:xf offset:0 atIndex:2]; [e setBytes:d2 length:8 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N+15)/16,1,1) threadsPerThreadgroup:MTLSizeMake(32,2,1)]; break;
                case K_T3: case K_T4: [e setBuffer:xhb offset:0 atIndex:2]; [e setBytes:d2 length:8 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)]; break;
                case K_T4K: [e setBuffer:xhb offset:0 atIndex:2]; [e setBytes:d2 length:8 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(32,k->tg,1)]; break;
                case K_MM: [e setBuffer:xf offset:0 atIndex:2]; [e setBytes:d3 length:12 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((N+63)/64,(M+k->mmTile-1)/k->mmTile,1) threadsPerThreadgroup:MTLSizeMake(32,4,1)]; break;
                case K_Q: [e setBuffer:([k->name hasSuffix:@"_f32"] ? xf : xhb) offset:0 atIndex:2]; [e setBytes:d2 length:8 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(N/k->nptg,1,1) threadsPerThreadgroup:MTLSizeMake(k->tg,1,1)]; break;
                case K_LUT: [e setBuffer:([k->name hasSuffix:@"_xf32"] ? xf : xtb) offset:0 atIndex:2]; [e setBytes:d4 length:16 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(N/k->nptg,1,1) threadsPerThreadgroup:MTLSizeMake(k->tg,1,1)]; break;
                }
            };
            // correctness run (copy 0)
            { float *p = dst.contents; for (size_t j = 0; j < (size_t)M * N; j++) p[j] = NAN;
              id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
              enc(e, 0); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
              if (cb.error) { printf("%d | %s | GPU ERROR %s\n", M, k->name.UTF8String, cb.error.localizedDescription.UTF8String); k->pso = nil; continue; }
              outs[i] = malloc((size_t)M * N * 4); memcpy(outs[i], p, (size_t)M * N * 4);
              double mx = 0, ss = 0; BOOL nan = NO;
              for (size_t j = 0; j < (size_t)M * N; j++) { if (isnan(p[j]) || isinf(p[j])) { nan = YES; continue; }
                  double d = fabs(p[j] - ref[j]); if (d > mx) mx = d; }
              for (int m = 0; m < M; m++) for (int j = 0; j < N; j++) ss += ref[(size_t)m * N + j] * ref[(size_t)m * N + j];
              rel[i] = mx / sqrt(ss / ((double)M * N)); ok[i] = !nan && rel[i] < 2e-2; }
            // timing
            double smp[7];
            for (int s = 0; s < 8; s++) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                for (int r = 0; r < reps; r++) enc(e, r % COPIES);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (s > 0) smp[s - 1] = (cb.GPUEndTime - cb.GPUStartTime) / reps * 1e6;
            }
            qsort(smp, 7, 8, cmpd); med[i] = smp[3]; mn[i] = smp[0];
        }
        double best = INFINITY; int bi = -1;
        for (int i = 0; i < nbase; i++) if (ks[i].pso && med[i] < best) { best = med[i]; bi = i; }
        for (int i = 0; i < n; i++) {
            if (!ks[i].pso) continue;
            double wbytes = (double)packs[ks[i].packset].wb + packs[ks[i].packset].sb;
            double gbps = wbytes / (med[i] * 1e-6) / 1e9, tf = 2.0 * M * N * K / (med[i] * 1e-6) / 1e12;
            double vb = NAN;
            if (bi >= 0 && outs[bi] && outs[i]) {
                double mx = 0, ss = 0;
                for (size_t j = 0; j < (size_t)M * N; j++) { double d = fabs((double)outs[i][j] - outs[bi][j]); if (!(d <= mx)) mx = isnan(d) ? INFINITY : d; ss += (double)outs[bi][j] * outs[bi][j]; }
                vb = mx / sqrt(ss / ((double)M * N));
            }
            double sp = bi >= 0 ? best / med[i] : NAN;
            printf("%-3d | %-28s | %9.1f | %9.1f | %8.1f | %7.3f | %9.2f | %6.2fx | %9.2e | %9.2e | %s\n", M, ks[i].name.UTF8String,
                   med[i], mn[i], gbps, tf, med[i] / M, sp, rel[i], vb, ok[i] ? "PASS" : "FAIL");
            fprintf(csv, "%d,%d,%d,%s,%.2f,%.2f,%.2f,%.4f,%.3f,%.3f,%.3e,%.3e,%s\n", N, K, M, ks[i].name.UTF8String, med[i], mn[i], gbps, tf, med[i] / M, sp, rel[i], vb, ok[i] ? "PASS" : "FAIL");
            free(outs[i]);
        }
        fflush(stdout);
    }
    fclose(csv);
  }
  return 0;
}
