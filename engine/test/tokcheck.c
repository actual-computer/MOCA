// toks parity/latency probe (driven by cua-eval/toks_parity.py).
//   tokcheck enc  <hf_dir> <records.bin> <out.txt>   records separated by NUL; one line of ids per record
//   tokcheck dec  <hf_dir> <ids.txt> <out.bin>        one line of ids per record -> NUL-separated decode / stream decode
//   tokcheck chat <hf_dir> <records.bin> <out.bin>    records = system NUL user NUL ntok NUL ...; rendered text, NUL-separated
//   tokcheck img  <hf_dir> <in.png> <out.f32> [reps]  normalized CHW f32; prints H W ntok best_ms
#include "../tok.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static char *slurp(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
  char *b = malloc(*n + 1); if (fread(b, 1, *n, f) != *n) exit(1); b[*n] = 0; fclose(f); return b;
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "see header\n"); return 2; }
  const char *mode = argv[1], *dir = argv[2];
  if (!strcmp(mode, "img")) {
    if (tok_img_open(dir)) return 1;
    int reps = argc > 5 ? atoi(argv[5]) : 1, H = 0, W = 0, nt = 0, nz = 0; double best = 1e9; float *px = NULL;
    for (int r = 0; r < reps; r++) { free(px); double t = now(); px = tok_image(argv[3], &H, &W, &nt, &nz); t = now() - t; if (!px) return 1; if (t < best) best = t; }
    FILE *f = fopen(argv[4], "wb"); fwrite(px, 4, (size_t)3 * H * W, f); fclose(f);
    printf("%d %d %d %.3f %d\n", H, W, nt, best * 1e3, nz); return 0;
  }
  if (tok_open(dir)) return 1;
  size_t n; char *b = slurp(argv[3], &n);
  FILE *o = fopen(argv[4], "wb");
  if (!strcmp(mode, "enc")) {
    double tt = 0; size_t bytes = 0;
    for (size_t i = 0; i < n;) {
      size_t L = strlen(b + i); int k;
      double t = now(); int *ids = tok_encode(b + i, L, &k); tt += now() - t; bytes += L;
      if (!ids) return 1;
      for (int j = 0; j < k; j++) fprintf(o, j ? " %d" : "%d", ids[j]);
      fputc('\n', o); free(ids); i += L + 1;
    }
    fprintf(stderr, "encode: %zu bytes in %.3f ms\n", bytes, tt * 1e3);
  } else if (!strcmp(mode, "dec")) {   // per line: full decode NUL stream-decode NUL
    for (char *line = strtok(b, "\n"); line; line = strtok(NULL, "\n")) {
      int cap = 1024, k = 0; int *ids = malloc(sizeof(int) * cap);
      for (char *p = line; *p;) { while (*p == ' ') p++; if (!*p) break; if (k == cap) ids = realloc(ids, sizeof(int) * (cap *= 2)); ids[k++] = (int)strtol(p, &p, 10); }
      size_t L; char *s = tok_decode(ids, k, &L); fwrite(s, 1, L, o); fputc(0, o); free(s);
      const char *q; tok_stream_begin();
      for (int j = 0; j < k; j++) { size_t m = tok_stream_push(ids[j], &q); fwrite(q, 1, m, o); }
      size_t m = tok_stream_end(&q); fwrite(q, 1, m, o); fputc(0, o); free(ids);
    }
  } else if (!strcmp(mode, "chat")) {
    for (size_t i = 0; i < n;) {
      const char *sys = b + i; i += strlen(sys) + 1; const char *usr = b + i; i += strlen(usr) + 1;
      int nt = atoi(b + i), th = strchr(b + i, 't') != NULL; i += strlen(b + i) + 1;   // "<n>[t]": t = enable_thinking
      char *s = tok_chat(*sys ? sys : NULL, usr, nt, th, NULL, NULL); fputs(s, o); fputc(0, o); free(s);
    }
  }
  fclose(o); return 0;
}
