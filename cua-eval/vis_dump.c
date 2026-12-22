// Engine vision tower only: read f32 [3,H,W] pixels in [0,1], run vision_encode (CPU), write f32 [rows, H_llm].
// Links the snapshot engine objects (no main.o). Usage: vis_dump <model_dir> <pix.f32> <H> <W> <out.f32> [kernels]
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>



int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: vis_dump <model_dir> <pix.f32> <H> <W> <out.f32> [neon|asm]\n"); return 1; }
  int H = atoi(argv[3]), W = atoi(argv[4]);
  const char *kern = argc > 6 ? argv[6] : "neon";
  if (!g_threads) { int nc = 0; size_t l = sizeof nc; sysctlbyname("hw.activecpu", &nc, &l, 0, 0); g_threads = nc > 0 ? nc : 8; }
  if (!strcmp(kern, "neon")) kernels_neon_init(); else if (!kernels_asm_init_variant(kern)) kernels_neon_init();
  char bin[1024]; snprintf(bin, sizeof bin, "%s/model.bin", argv[1]);
  model m; model_load(&m, bin, NULL);
  size_t n = (size_t)3 * H * W; float *px = malloc(n * 4);
  FILE *f = fopen(argv[2], "rb"); if (!f || fread(px, 4, n, f) != n) { fprintf(stderr, "bad pixels\n"); return 1; } fclose(f);
  float *ve = malloc((size_t)(H / 32) * (W / 32) * m.H * 4);
  double t0 = now_s(); int nv = vision_encode(&m, px, H, W, ve); double dt = now_s() - t0;
  if (nv < 0) { fprintf(stderr, "vision_encode failed %d\n", nv); return 1; }
  f = fopen(argv[5], "wb"); fwrite(ve, 4, (size_t)nv * m.H, f); fclose(f);
  printf("{\"rows\":%d,\"dim\":%d,\"vision_s\":%.3f,\"threads\":%d,\"kernels\":\"%s\"}\n", nv, m.H, dt, g_threads, kern);
  return 0;
}
