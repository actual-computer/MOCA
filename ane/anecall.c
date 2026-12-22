// Per-call latency of a compiled Core ML program through the nm5_ane bridge (single fp16 input/output, same shape).
// usage: anecall MODEL.mlmodelc IN_NAME OUT_NAME C T [n] [units]
#include <stdio.h>
#include <stdlib.h>
#include "nm5_ane.h"

int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: anecall M.mlmodelc in out C T [n] [units]\n"); return 1; }
  int C = atoi(argv[4]), T = atoi(argv[5]), n = argc > 6 ? atoi(argv[6]) : 50, u = argc > 7 ? atoi(argv[7]) : 0;
  nm5_ane *h = nm5_ane_load(argv[1], u); if (!h) return 1;
  int sh[1][4] = {{1, C, 1, T}};
  uint16_t *x = calloc((size_t)C * T, 2), *y = calloc((size_t)C * T, 2);
  for (size_t i = 0; i < (size_t)C * T; i++) x[i] = 0x2e66;   // ~0.1 in fp16
  const char *in[1] = {argv[2]}, *out[1] = {argv[3]}; void *xi[1] = {x}, *yo[1] = {y};
  double best = 1e9, sum = 0, ms;
  for (int i = 0; i < n + 3; i++) {
    if (nm5_ane_predict(h, 1, in, xi, sh, 1, out, yo, sh, &ms)) return 2;
    if (i >= 3) { sum += ms; if (ms < best) best = ms; }
  }
  printf("%s C=%d T=%d units=%d: best %.3f ms mean %.3f ms (n=%d) y[0]=%04x\n", argv[1], C, T, u, best, sum / n, n, y[0]);
  nm5_ane_free(h); return 0;
}
