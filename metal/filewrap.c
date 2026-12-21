// Role G: zero-copy check on a real read-only file mapping (the engine's model.bin path):
// mmap(PROT_READ, MAP_SHARED) -> nm5_mtl_wrap -> fp8 GEMV over the whole file as [N=len/K, K=4096]
// (bytes interpreted as e4m3), compared with a CPU reference; reports wrap time and cold/warm GB/s.
// Usage: filewrap <file> [MB]
#include "nm5_metal.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float E4M3(uint8_t b) { int s = b & 0x80, e = (b >> 3) & 15, m = b & 7; float v = e == 0 ? ldexpf(m / 8.f, -6) : ldexpf(1 + m / 8.f, e - 7); if (e == 15 && m == 7) v = 480; /* kernel has no NaN path */ return s ? -v : v; }

int main(int argc, char **argv) {
  if (argc < 2 || nm5_mtl_init("metal/build/nm5.metallib")) return 1;
  int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
  size_t len = st.st_size; if (argc > 2) { size_t mb = (size_t)atol(argv[2]) << 20; if (mb < len) len = mb; }
  uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) { perror("mmap"); return 1; }
  double t0 = now();
  if (nm5_mtl_wrap(map, st.st_size)) return 1;
  printf("wrap %.1f MB read-only file mapping: %.3f ms\n", st.st_size / 1e6, (now() - t0) * 1e3);
  int K = 4096, N = (int)(len / K) / 16 * 16;
  uint16_t *xh = nm5_mtl_alloc(K * 2); float *y = nm5_mtl_alloc((size_t)N * 4), *x = malloc(K * 4);
  for (int k = 0; k < K; k++) { _Float16 h = (_Float16)((k % 7) * 0.01f - 0.03f); memcpy(&xh[k], &h, 2); x[k] = (float)h; }
  for (int rep = 0; rep < 3; rep++) {
    double w0 = now();
    nm5_mtl_begin(); nm5_mtl_fp8(map, N, K, 1.0f, xh, y, 0); nm5_mtl_end();
    double g = nm5_mtl_last_gpu_ms(), w = (now() - w0) * 1e3;
    printf("%s: %.1f MB, gpu %.3f ms (%.1f GB/s), wall %.3f ms\n", rep ? "warm" : "cold", (double)N * K / 1e6, g, (double)N * K / g / 1e6, w);
  }
  if (getenv("ANON")) {
    uint8_t *a = nm5_mtl_alloc(len); memcpy(a, map, len);
    for (int rep = 0; rep < 3; rep++) { nm5_mtl_begin(); nm5_mtl_fp8(a, N, K, 1.0f, xh, y, 0); nm5_mtl_end();
      double g = nm5_mtl_last_gpu_ms(); printf("anon copy: gpu %.3f ms (%.1f GB/s)\n", g, (double)N * K / g / 1e6); }
  }
  double num = 0, den = 0; int bad = 0;
  for (int n = 0; n < N; n += 97) {
    double a = 0; for (int k = 0; k < K; k++) a += E4M3(map[(size_t)n * K + k]) * x[k];
    if (!isfinite(y[n])) { bad++; continue; }   // e4m3 NaN codes in arbitrary bytes
    num += (y[n] - a) * (y[n] - a); den += a * a;
  }
  printf("check rel_l2 %.2e (%d rows with NaN codes skipped)\n", sqrt(num / (den + 1e-30)), bad);
  return 0;
}
