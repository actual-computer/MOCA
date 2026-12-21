// Kernel throughput microbench through the engine ABI: GB/s of weight bytes streamed.
#include "../engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  int N = argc > 1 ? atoi(argv[1]) : 18560, K = argc > 2 ? atoi(argv[2]) : 4096;
  g_threads = argc > 3 ? atoi(argv[3]) : 18;
  const char *ks = argc > 4 ? argv[4] : "neon";
  if (!strcmp(ks, "asm")) kernels_asm_init(); else kernels_neon_init();
  float *x = malloc((size_t)K * 4), *y = malloc((size_t)N * 4);
  for (int i = 0; i < K; i++) x[i] = (i % 7) * 0.1f - 0.3f;
  struct { tfmt f; const char *n; size_t bytes; } F[] = {
    {F_FP8, "fp8", (size_t)N * K}, {F_NVFP4, "nvfp4", (size_t)N * K / 2 + (size_t)N * K / 16}, {F_BF16, "bf16", (size_t)N * K * 2}};
  for (int f = 0; f < 3; f++) {
    uint8_t *W = malloc(F[f].bytes); for (size_t i = 0; i < F[f].bytes; i++) W[i] = (uint8_t)(i * 2654435761u >> 13) & 0x77;
    tensor t = {.name = "w", .fmt = F[f].f, .ndim = 2, .shape = {N, K}, .data = W, .nbytes = F[f].bytes, .scale = 1};
    linear(&t, x, 1, y);
    int it = 20; double t0 = now_s();
    for (int i = 0; i < it; i++) linear(&t, x, 1, y);
    double dt = (now_s() - t0) / it;
    printf("%-5s %-5s N=%d K=%d threads=%d  %.3f ms  %.1f GB/s\n", KS.name, F[f].n, N, K, g_threads, dt * 1e3, F[f].bytes / dt / 1e9);
    free(W);
  }
  return 0;
}
