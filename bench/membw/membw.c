// Sustained DRAM read bandwidth on CPU: NEON vs SME2 streaming loads.
// usage: membw <neon|sme|sme_nt> <threads> [GiB=8] [iters=5]
// Each thread streams its own disjoint slice of a buffer far larger than SLC.
// Reports best and median aggregate GB/s (1 GB = 1e9 bytes).
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/qos.h>
#include <time.h>

uint64_t membw_neon_read(const void *p, size_t bytes);
uint64_t membw_sme_read(const void *p, size_t bytes);
uint64_t membw_sme_read_nt(const void *p, size_t bytes);
typedef uint64_t (*rd_fn)(const void *, size_t);

static rd_fn fn;
static uint8_t *buf;
static size_t slice;
static int nthr;
static volatile int go_gen = 0;
static volatile int done_cnt = 0;
static volatile uint64_t sink;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { int id; int iters; } targ;

static void *worker(void *a) {
  targ *t = a;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  for (int it = 0; it < t->iters; it++) {
    while (go_gen <= it) __asm__ volatile("yield");
    sink ^= fn(buf + (size_t)t->id * slice, slice);
    __atomic_fetch_add(&done_cnt, 1, __ATOMIC_SEQ_CST);
  }
  return 0;
}

static int cmpd(const void *a, const void *b) {
  double x = *(double *)a, y = *(double *)b;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: membw <neon|sme|sme_nt> <threads> [GiB] [iters]\n"); return 1; }
  fn = !strcmp(argv[1], "neon") ? membw_neon_read : !strcmp(argv[1], "sme") ? membw_sme_read : membw_sme_read_nt;
  nthr = atoi(argv[2]);
  double gib = argc > 3 ? atof(argv[3]) : 8;
  int iters = argc > 4 ? atoi(argv[4]) : 5;
  size_t total = (size_t)(gib * (1ull << 30));
  slice = (total / nthr) & ~(size_t)16383;
  total = slice * nthr;
  buf = aligned_alloc(16384, total);
  memset(buf, 1, total); // fault in
  pthread_t th[64]; targ ta[64];
  for (int i = 0; i < nthr; i++) { ta[i] = (targ){i, iters + 1}; pthread_create(&th[i], 0, worker, &ta[i]); }
  double r[64]; int nr = 0;
  for (int it = 0; it <= iters; it++) {
    done_cnt = 0;
    double t0 = now();
    __atomic_store_n(&go_gen, it + 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&done_cnt, __ATOMIC_SEQ_CST) < nthr) __asm__ volatile("yield");
    double dt = now() - t0;
    if (it > 0) r[nr++] = total / dt / 1e9; // first iteration is warmup
  }
  for (int i = 0; i < nthr; i++) pthread_join(th[i], 0);
  qsort(r, nr, sizeof(double), cmpd);
  printf("mode=%s threads=%d bytes=%zu best=%.1f GB/s median=%.1f GB/s\n", argv[1], nthr, total, r[nr - 1], r[nr / 2]);
  return 0;
}
