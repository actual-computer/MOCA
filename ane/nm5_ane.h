// Opt-in Core ML (public API) bridge for running compiled .mlmodelc programs on the Apple Neural Engine.
// Enabled by the caller only when NM5_ANE=1 (nm5_ane_enabled). fp16 tensors, caller-owned memory (no copies in or out:
// inputs are wrapped with MLMultiArray initWithDataPointer, outputs land in caller buffers via outputBackings).
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct nm5_ane nm5_ane;
int nm5_ane_enabled(void);                                   // getenv("NM5_ANE") == "1"
nm5_ane *nm5_ane_load(const char *mlmodelc, int units);      // units: 0 CPU_AND_NE, 1 CPU_AND_GPU, 2 ALL, 3 CPU
// n_in inputs / n_out outputs, each fp16 with a rank-4 shape; returns 0 on success, wall ms in *ms if non-NULL.
int nm5_ane_predict(nm5_ane *h, int n_in, const char *const *in_names, void *const *in, const int (*in_shape)[4],
                    int n_out, const char *const *out_names, void *const *out, const int (*out_shape)[4], double *ms);
void nm5_ane_free(nm5_ane *h);
#ifdef __cplusplus
}
#endif
