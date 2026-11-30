// Ternary code histogram + entropy of the PQ2-vt8 cache (CPU only, read-only mmap).
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dispatch/dispatch.h>
typedef struct { uint64_t h, qo, so, qb, sb; uint32_t k, n; } E;
static double H(const uint64_t *c, int n) { double t = 0, h = 0; for (int i = 0; i < n; i++) t += c[i];
  for (int i = 0; i < n; i++) if (c[i]) { double p = c[i] / t; h -= p * log2(p); } return h; }
int main(int argc, char **argv) {
  int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
  const uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  uint64_t cnt; memcpy(&cnt, m + 8, 8); const E *e = (const E *)(m + 16);
  static uint64_t hist[512][4], pair[512][16], sc[512][65536 / 64];
  dispatch_apply(cnt, dispatch_get_global_queue(0, 0), ^(size_t i) {
    const uint32_t *q = (const uint32_t *)(m + e[i].qo); size_t nw = e[i].qb / 4;
    uint64_t h[4] = {0}, p[16] = {0};
    for (size_t w = 0; w < nw; w++) { uint32_t v = q[w];
      for (int b = 0; b < 16; b++) { uint32_t c = (v >> (2 * b)) & 3; h[c]++; }
      for (int b = 0; b < 8; b++) { uint32_t c0 = (v >> (2 * b)) & 3, c1 = (v >> (16 + 2 * b)) & 3; p[c0 * 4 + c1]++; } }
    memcpy(hist[i], h, sizeof h); memcpy(pair[i], p, sizeof p);
  });
  uint64_t h[4] = {0}, p[16] = {0}, qb = 0, sb = 0, nw = 0;
  for (uint64_t i = 0; i < cnt; i++) { for (int c = 0; c < 4; c++) h[c] += hist[i][c];
    for (int c = 0; c < 16; c++) p[c] += pair[i][c]; qb += e[i].qb; sb += e[i].sb; }
  for (int c = 0; c < 4; c++) nw += h[c];
  printf("matrices %llu  weights %.3fG  qs %.3f GB  scales %.3f GB\n", cnt, nw / 1e9, qb / 1e9, sb / 1e9);
  printf("code0(-1) %.4f  code1(0) %.4f  code2(+1) %.4f  code3 %.6f\n", h[0] / (double)nw, h[1] / (double)nw, h[2] / (double)nw, h[3] / (double)nw);
  double h1 = H(h, 4), h2 = H(p, 16) / 2;
  printf("entropy order-0 %.4f bits/weight, adjacent-pair joint %.4f bits/weight\n", h1, h2);
  // worst/best matrices by zero fraction
  double zmin = 1, zmax = 0; for (uint64_t i = 0; i < cnt; i++) { double t = hist[i][0] + hist[i][1] + hist[i][2];
    double z = hist[i][1] / t; if (z < zmin) zmin = z; if (z > zmax) zmax = z; }
  printf("per-matrix zero fraction range %.4f .. %.4f\n", zmin, zmax);
  double scale_bpw = sb * 8.0 / nw;
  printf("total now %.4f bpw; base-3 (5 trits/byte) %.4f bpw; order-0 entropy bound %.4f bpw (+scales %.4f)\n",
         (qb + sb) * 8.0 / nw, 8.0 / 5 + scale_bpw, h1 + scale_bpw, scale_bpw);
  return 0;
}
