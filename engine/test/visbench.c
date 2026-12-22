// Vision tower bench + parity: visbench <model_dir> <pix.f32> <H> <W> [ref.f32] [reps] [out.f32]
// NM5_VISION=metal|cpu selects the tower (metal default when built with METAL=1). Prints rel L2 vs ref.
#include "../engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: visbench <model_dir> <pix.f32> <H> <W> [ref.f32] [reps] [out.f32]\n"); return 1; }
  int H = atoi(argv[3]), W = atoi(argv[4]), reps = argc > 6 ? atoi(argv[6]) : 3;
  if (!getenv("NM5_VISION")) setenv("NM5_VISION", "metal", 0);
  if (!g_threads) { int nc = 0; size_t l = sizeof nc; sysctlbyname("hw.activecpu", &nc, &l, 0, 0); g_threads = nc > 0 ? nc : 8; }
  kernels_neon_init();
  char bin[1024]; snprintf(bin, sizeof bin, "%s/model.bin", argv[1]);
  model m; model_load(&m, bin, NULL);
  size_t n = (size_t)3 * H * W; float *px = malloc(n * 4);
  FILE *f = fopen(argv[2], "rb"); if (!f || fread(px, 4, n, f) != n) { fprintf(stderr, "bad pixels\n"); return 1; } fclose(f);
  size_t no = (size_t)(H / 32) * (W / 32) * m.H; float *ve = malloc(no * 4);
  double best = 1e9; int nv = 0;
  for (int r = 0; r < reps; r++) { double t0 = now_s(); nv = vision_encode(&m, px, H, W, ve); double dt = now_s() - t0; if (dt < best) best = dt;
    fprintf(stderr, "rep %d: %.1f ms\n", r, dt * 1e3); }
  if (nv < 0) { fprintf(stderr, "vision_encode failed %d\n", nv); return 1; }
  double rel = -1;
  if (argc > 5 && strcmp(argv[5], "-")) {
    float *ref = malloc(no * 4); f = fopen(argv[5], "rb");
    if (f && fread(ref, 4, no, f) == no) { double a = 0, b = 0; for (size_t i = 0; i < no; i++) { double d = ve[i] - ref[i]; a += d * d; b += (double)ref[i] * ref[i]; } rel = sqrt(a / b); }
    if (f) fclose(f);
  }
  if (argc > 7) { f = fopen(argv[7], "wb"); fwrite(ve, 4, no, f); fclose(f); }
  printf("{\"rows\":%d,\"tower\":\"%s\",\"prec\":\"%s\",\"best_ms\":%.1f,\"rel_l2\":%.3e}\n", nv, getenv("NM5_VISION"),
         getenv("NM5_VIS_PREC") ? getenv("NM5_VIS_PREC") : "f32", best * 1e3, rel);
  return 0;
}
