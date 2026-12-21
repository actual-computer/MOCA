// Microbenchmark driver for kernels/bw.S probes.
// Build: see kernels/Makefile (make probe). Run: ./build/probe
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nm5_kernels.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { int kind; void *buf; size_t bytes; uint64_t iters; int reps; double t; } job_t;

// barrier shim (macOS lacks pthread_barrier)
typedef struct { pthread_mutex_t m; pthread_cond_t c; int n, cnt, gen; } bar_t;
static bar_t g_bar;
static void bar_init(bar_t *b, int n) { pthread_mutex_init(&b->m, 0); pthread_cond_init(&b->c, 0); b->n = n; b->cnt = 0; b->gen = 0; }
static void bar_wait(bar_t *b) {
    pthread_mutex_lock(&b->m); int g = b->gen;
    if (++b->cnt == b->n) { b->cnt = 0; b->gen++; pthread_cond_broadcast(&b->c); }
    else while (g == b->gen) pthread_cond_wait(&b->c, &b->m);
    pthread_mutex_unlock(&b->m);
}

static void run_kind(job_t *j) {
    switch (j->kind) {
    case 0: nm5_neon_read(j->buf, j->bytes); break;
    case 1: nm5_sme_read(j->buf, j->bytes); break;
    case 2: nm5_sme_fmopa_f32(j->iters); break;
    case 3: nm5_sme_bfmopa(j->iters); break;
    case 4: nm5_sme_smopa_i8(j->iters); break;
    case 5: nm5_ssve_sdot(j->iters); break;
    case 6: nm5_sme_za_sdot(j->iters); break;
    case 7: nm5_neon_sdot(j->iters); break;
    case 8: nm5_neon_fmla(j->iters); break;
    }
}
static void *worker(void *a) {
    job_t *j = a;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    run_kind(j); // warm
    bar_wait(&g_bar);
    double t0 = now();
    for (int r = 0; r < j->reps; r++) run_kind(j);
    j->t = now() - t0;
    return 0;
}
// ops per iter / per byte for reporting
static const char *names[] = {"neon_read", "sme_read", "fmopa_f32", "bfmopa", "smopa_i8", "ssve_sdot", "za_sdot_vgx4", "neon_sdot", "neon_fmla"};
static const double ops_per_iter[] = {0, 0, 16 * 512.0, 16 * 1024.0, 16 * 2048.0, 16 * 128.0, 16 * 512.0, 16 * 32.0, 16 * 8.0};

static void run(int kind, int nth, size_t bytes_per_thread, uint64_t iters, int reps) {
    pthread_t th[64]; job_t jb[64];
    bar_init(&g_bar, nth);
    for (int i = 0; i < nth; i++) {
        jb[i] = (job_t){.kind = kind, .bytes = bytes_per_thread, .iters = iters, .reps = reps};
        if (kind <= 1) { jb[i].buf = aligned_alloc(16384, bytes_per_thread); memset(jb[i].buf, 1, bytes_per_thread); }
        pthread_create(&th[i], 0, worker, &jb[i]);
    }
    double tmax = 0;
    for (int i = 0; i < nth; i++) { pthread_join(th[i], 0); if (jb[i].t > tmax) tmax = jb[i].t; if (jb[i].buf) free(jb[i].buf); }
    if (kind <= 1) printf("%-14s threads=%2d  bytes/thr=%8.1fMB  %8.1f GB/s\n", names[kind], nth, bytes_per_thread / 1e6, (double)bytes_per_thread * reps * nth / tmax / 1e9);
    else printf("%-14s threads=%2d  %9.1f GOP/s  (%.1f per thread)\n", names[kind], nth, ops_per_iter[kind] * iters * reps * nth / tmax / 1e9, ops_per_iter[kind] * iters * reps / tmax / 1e9);
}

int main(int argc, char **argv) {
    printf("SVL = %llu bytes\n", (unsigned long long)nm5_sme_svl_bytes());
    const char *only = argc > 1 ? argv[1] : "all";
    int ths[] = {1, 2, 4, 6, 8, 12, 18};
    if (!strcmp(only, "all") || !strcmp(only, "bw")) {
        for (int k = 0; k <= 1; k++) {
            for (unsigned t = 0; t < sizeof ths / sizeof *ths; t++) run(k, ths[t], (size_t)1 << 28, 0, 4);   // 256MB/thread DRAM
            run(k, 1, 1 << 16, 0, 20000);  // L1-resident
            run(k, 1, 1 << 22, 0, 400);    // L2-resident
        }
    }
    if (!strcmp(only, "all") || !strcmp(only, "compute")) {
        for (int k = 2; k <= 8; k++)
            for (unsigned t = 0; t < sizeof ths / sizeof *ths; t++) run(k, ths[t], 0, 2000000, 3);
    }
    return 0;
}
