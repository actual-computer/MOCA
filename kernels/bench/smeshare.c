// Per-cluster SME sharing probe: N threads run fmopa (SME) or NEON sdot; each thread samples
// the CPU number it runs on (pthread_cpu_number_np) and reports its own throughput.
// Run: ./build/smeshare [fmopa|sdot] nthreads
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nm5_kernels.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cpu(void) { size_t c = 99; pthread_cpu_number_np(&c); return (int)c; }
static int kind; static volatile int go;
typedef struct { double gops; int cpus[8]; int ncpu; } res_t;
static void *w(void *a) {
    res_t *r = a; pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (!go) ;
    double t0 = now(); uint64_t it = 2000000; int reps = 6;
    for (int i = 0; i < reps; i++) {
        int c = cpu(), seen = 0;
        for (int j = 0; j < r->ncpu; j++) if (r->cpus[j] == c) seen = 1;
        if (!seen && r->ncpu < 8) r->cpus[r->ncpu++] = c;
        if (kind) nm5_neon_sdot(it); else nm5_sme_fmopa_f32(it);
    }
    r->gops = (kind ? 16 * 32.0 : 16 * 512.0) * it * reps / (now() - t0) / 1e9;
    return 0;
}
int main(int argc, char **argv) {
    kind = argc > 1 && !strcmp(argv[1], "sdot"); int n = argc > 2 ? atoi(argv[2]) : 4;
    pthread_t th[32]; res_t r[32]; memset(r, 0, sizeof r);
    for (int i = 0; i < n; i++) pthread_create(&th[i], 0, w, &r[i]);
    go = 1; double tot = 0;
    for (int i = 0; i < n; i++) pthread_join(th[i], 0);
    for (int i = 0; i < n; i++) {
        printf("thr %2d %8.1f GOP/s cpus:", i, r[i].gops); tot += r[i].gops;
        for (int j = 0; j < r[i].ncpu; j++) printf(" %d", r[i].cpus[j]); printf("\n");
    }
    printf("%s threads=%d total %.1f GOP/s\n", kind ? "neon_sdot" : "sme_fmopa_f32", n, tot);
}
