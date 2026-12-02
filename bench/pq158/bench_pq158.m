// Build: clang -O2 -fobjc-arc bench_pq158.m -framework Metal -framework Foundation -o bench_pq158
// Run:   bench/run_safe.sh --need-gb 2 --timeout 120 -- ./bench/pq158/bench_pq158
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }
static uint32_t rng_s = 12345;
static uint32_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return rng_s; }

// TQ1_0-style encode of n digits (n<=5), first digit most significant, into one byte.
static uint8_t enc_digits(const int *d, int n) {
    int val = 0, pow = 1;
    for (int i = 0; i < n; i++) { val = val * 3 + d[i]; pow *= 3; }
    return (uint8_t)((val * 256 + (pow - 1)) / pow);
}
static int dec_digit(uint8_t enc, int n) { int p = 1; for (int i = 0; i < n; i++) p *= 3; return (((enc * p) & 255) * 3) >> 8; }

static int cmpf(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

typedef struct { int N, K; } Shape;

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"bench/pq158/pq158.metal" encoding:NSUTF8StringEncoding error:&err];
        if (!src) { src = [NSString stringWithContentsOfFile:@"pq158.metal" encoding:NSUTF8StringEncoding error:&err]; }
        if (!src) { NSLog(@"cannot read pq158.metal"); return 1; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { NSLog(@"compile failed: %@", err); return 1; }
        NSArray *names = @[@"mv_pq2_vt8", @"mv_pq158_arith", @"mv_pq158_lut"];
        NSMutableArray<id<MTLComputePipelineState>> *ps = [NSMutableArray array];
        for (NSString *n in names) {
            id<MTLFunction> f = [lib newFunctionWithName:n];
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!p) { NSLog(@"pipeline %@ failed: %@", n, err); return 1; }
            [ps addObject:p];
        }
        Shape shapes[] = { {12288, 4096}, {4096, 12288}, {8192, 4096}, {4096, 4096} };
        printf("%-14s %-16s %10s %10s %10s %10s\n", "shape NxK", "kernel", "bytes/blk", "median_us", "GB/s", "max_rel_err");
        for (int si = 0; si < 4; si++) {
            int N = shapes[si].N, K = shapes[si].K, nb = K / 128, nt = N / 8;
            int8_t *t = malloc((size_t)N * K); uint16_t *s = malloc((size_t)N * nb * 2);
            for (size_t i = 0; i < (size_t)N * K; i++) t[i] = (int8_t)(rnd() % 3) - 1;
            for (size_t i = 0; i < (size_t)N * nb; i++) s[i] = f2h(0.01f + (rnd() % 1000) * 1e-5f);
            float *x = malloc(K * 4); for (int i = 0; i < K; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
            // reference
            float *ref = malloc(N * 4);
            for (int n = 0; n < N; n++) { double acc = 0; for (int b = 0; b < nb; b++) { double bs = 0; for (int k = 0; k < 128; k++) bs += t[(size_t)n * K + b * 128 + k] * x[b * 128 + k]; acc += bs * h2f(s[n * nb + b]); } ref[n] = (float)acc; }
            // pack baseline: [tile][ib][it][row] u32, scales [tile][ib][row] half
            size_t qs_bytes = (size_t)nt * nb * 64 * 4;
            uint32_t *qs = calloc(1, qs_bytes); uint16_t *sc = malloc((size_t)nt * nb * 8 * 2);
            for (int tl = 0; tl < nt; tl++) for (int ib = 0; ib < nb; ib++) {
                for (int r = 0; r < 8; r++) sc[((size_t)tl * nb + ib) * 8 + r] = s[(tl * 8 + r) * nb + ib];
                for (int it = 0; it < 8; it++) for (int r = 0; r < 8; r++) {
                    const int8_t *row = t + (size_t)(tl * 8 + r) * K + ib * 128 + it * 16;
                    uint32_t w = 0;
                    for (int j = 0; j < 8; j++) w |= (uint32_t)(row[2 * j] + 1) << (2 * j) | (uint32_t)(row[2 * j + 1] + 1) << (16 + 2 * j);
                    qs[(((size_t)tl * nb + ib) * 8 + it) * 8 + r] = w;
                }
            }
            // pack PQ1_58
            size_t m158_bytes = (size_t)nt * nb * 208; uint8_t *m158 = calloc(1, m158_bytes);
            for (int tl = 0; tl < nt; tl++) for (int ib = 0; ib < nb; ib++) {
                uint8_t *blk = m158 + ((size_t)tl * nb + ib) * 208;
                for (int r = 0; r < 8; r++) {
                    int d15[8];
                    for (int it = 0; it < 8; it++) {
                        const int8_t *row = t + (size_t)(tl * 8 + r) * K + ib * 128 + it * 16;
                        int dd[16]; for (int e = 0; e < 16; e++) dd[e] = row[e] + 1;
                        for (int j = 0; j < 3; j++) blk[it * 24 + r * 3 + j] = enc_digits(dd + 5 * j, 5);
                        d15[it] = dd[15];
                    }
                    blk[192 + r * 2 + 0] = enc_digits(d15, 5);
                    blk[192 + r * 2 + 1] = enc_digits(d15 + 5, 3);
                }
            }
            // self-check decode on host
            { int bad = 0; for (int tl = 0; tl < 2 && tl < nt; tl++) { uint8_t *blk = m158 + (size_t)tl * nb * 208; for (int r = 0; r < 8; r++) for (int it = 0; it < 8; it++) {
                const int8_t *row = t + (size_t)(tl * 8 + r) * K + it * 16;
                for (int e = 0; e < 15; e++) if (dec_digit(blk[it * 24 + r * 3 + e / 5], e % 5) - 1 != row[e]) bad++;
                int d = it < 5 ? dec_digit(blk[192 + r * 2], it) : dec_digit(blk[192 + r * 2 + 1], it - 5);
                if (d - 1 != row[15]) bad++; } }
              if (bad) { printf("host decode self-check FAILED (%d)\n", bad); return 1; } }
            size_t bytes_per[2] = { qs_bytes + (size_t)nt * nb * 16, m158_bytes + (size_t)nt * nb * 16 };
            int rot = (int)((384ull << 20) / bytes_per[0]); if (rot < 4) rot = 4; if (rot > 24) rot = 24;
            id<MTLBuffer> bx = [dev newBufferWithBytes:x length:K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
            uint32_t dims[2] = { (uint32_t)K, (uint32_t)N };
            for (int ki = 0; ki < 3; ki++) {
                void *wsrc = ki == 0 ? (void *)qs : (void *)m158; size_t wlen = ki == 0 ? qs_bytes : m158_bytes;
                NSMutableArray *wb = [NSMutableArray array], *sb = [NSMutableArray array];
                for (int i = 0; i < rot; i++) {
                    [wb addObject:[dev newBufferWithBytes:wsrc length:wlen options:MTLResourceStorageModeShared]];
                    [sb addObject:[dev newBufferWithBytes:sc length:(size_t)nt * nb * 16 options:MTLResourceStorageModeShared]];
                }
                id<MTLComputePipelineState> p = ps[ki];
                const int iters = 40, reps = 9; double times[9];
                float maxrel = 0;
                for (int rep = -1; rep < reps; rep++) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p];
                    for (int it = 0; it < iters; it++) {
                        [e setBuffer:wb[it % rot] offset:0 atIndex:0]; [e setBuffer:sb[it % rot] offset:0 atIndex:1];
                        [e setBuffer:bx offset:0 atIndex:2]; [e setBuffer:by offset:0 atIndex:3];
                        [e setBytes:dims length:8 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    }
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (rep >= 0) times[rep] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / iters;
                }
                float *y = (float *)by.contents; double mr = 0, rmax = 0; for (int n = 0; n < N; n++) { if (fabs(ref[n]) > rmax) rmax = fabs(ref[n]); }
                for (int n = 0; n < N; n++) { double e = fabs(y[n] - ref[n]) / (rmax + 1e-9); if (e > mr) mr = e; }
                maxrel = (float)mr;
                qsort(times, reps, sizeof(double), cmpf);
                double med = times[reps / 2];
                printf("%5dx%-8d %-16s %10zu %10.1f %10.1f %10.2e\n", N, K, [names[ki] UTF8String], bytes_per[ki ? 1 : 0] / ((size_t)nt * nb), med, (double)bytes_per[ki ? 1 : 0] / (med * 1e-6) / 1e9, maxrel);
            }
            free(t); free(s); free(x); free(ref); free(qs); free(sc); free(m158);
        }
    }
    return 0;
}
