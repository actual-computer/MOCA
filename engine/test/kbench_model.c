// Time individual linears on mmapped model weights (page-cache resident) vs the engine ABI.
#include "../engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  kernels_neon_init(); if (argc > 2 && !strcmp(argv[2], "asm")) kernels_asm_init();
  g_threads = argc > 3 ? atoi(argv[3]) : 16; model m; char b[512]; snprintf(b, sizeof b, "%s/model.bin", argv[1]); model_load(&m, b, NULL);
  tensor *ts[] = {m.lm_head, m.L[0].in_proj, m.L[0].out_proj, m.L[1].sh_up, m.L[1].fc1, m.L[1].gate};
  const char *nm[] = {"lm_head", "mamba.in_proj", "mamba.out_proj", "shared.up", "fc1_latent", "router"};
  float *x = calloc(1 << 16, 4), *y = malloc(sizeof(float) << 18);
  for (int i = 0; i < 1 << 16; i++) x[i] = 0.01f * (i % 13);
  for (int i = 0; i < 6; i++) {
    for (int r = 0; r < 3; r++) {
      double t0 = now_s(); linear(ts[i], x, 1, y); double dt = now_s() - t0;
      printf("%-15s %8.2f MB  %.3f ms  %.1f GB/s\n", nm[i], ts[i]->nbytes / 1e6, dt * 1e3, ts[i]->nbytes / dt / 1e9);
    }
  }
}
