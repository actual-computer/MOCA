// Core ML bridge (public API only). See nm5_ane.h.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>
#include "nm5_ane.h"

struct nm5_ane { void *model; };   // retained MLModel (CFBridgingRetain)

int nm5_ane_enabled(void) { const char *e = getenv("NM5_ANE"); return e && !strcmp(e, "1"); }

static double now_ms(void) {
  static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
  return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-6;
}

nm5_ane *nm5_ane_load(const char *path, int units) {
  @autoreleasepool {
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    cfg.computeUnits = units == 1 ? MLComputeUnitsCPUAndGPU : units == 2 ? MLComputeUnitsAll : units == 3 ? MLComputeUnitsCPUOnly
                                                                                                      : MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)] configuration:cfg error:&err];
    if (!m) { fprintf(stderr, "nm5_ane_load %s: %s\n", path, err.localizedDescription.UTF8String); return NULL; }
    nm5_ane *h = calloc(1, sizeof *h); h->model = (void *)CFBridgingRetain(m); return h;
  }
}

static MLMultiArray *wrap(void *p, const int s[4]) {
  NSArray *shape = @[@(s[0]), @(s[1]), @(s[2]), @(s[3])];
  NSArray *strides = @[@(s[1] * s[2] * s[3]), @(s[2] * s[3]), @(s[3]), @1];
  NSError *err = nil;
  MLMultiArray *a = [[MLMultiArray alloc] initWithDataPointer:p shape:shape dataType:MLMultiArrayDataTypeFloat16
                                                      strides:strides deallocator:nil error:&err];
  if (!a) fprintf(stderr, "nm5_ane wrap: %s\n", err.localizedDescription.UTF8String);
  return a;
}

int nm5_ane_predict(nm5_ane *h, int n_in, const char *const *in_names, void *const *in, const int (*in_shape)[4],
                    int n_out, const char *const *out_names, void *const *out, const int (*out_shape)[4], double *ms) {
  @autoreleasepool {
    MLModel *m = (__bridge MLModel *)h->model;
    NSMutableDictionary *feats = [NSMutableDictionary new], *backs = [NSMutableDictionary new];
    for (int i = 0; i < n_in; i++) { MLMultiArray *a = wrap(in[i], in_shape[i]); if (!a) return -1; feats[@(in_names[i])] = a; }
    for (int i = 0; i < n_out; i++) { MLMultiArray *a = wrap(out[i], out_shape[i]); if (!a) return -1; backs[@(out_names[i])] = a; }
    NSError *err = nil;
    MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feats error:&err];
    MLPredictionOptions *opt = [MLPredictionOptions new]; opt.outputBackings = backs;
    double t0 = now_ms();
    id<MLFeatureProvider> r = [m predictionFromFeatures:fp options:opt error:&err];
    if (!r) { fprintf(stderr, "nm5_ane_predict: %s\n", err.localizedDescription.UTF8String); return -2; }
    // Core ML may ignore a backing (e.g. layout mismatch): copy the result into the caller buffer then.
    for (int i = 0; i < n_out; i++) {
      MLMultiArray *a = [r featureValueForName:@(out_names[i])].multiArrayValue;
      if (a && a.dataType == MLMultiArrayDataTypeFloat16) {
        size_t n = (size_t)out_shape[i][0] * out_shape[i][1] * out_shape[i][2] * out_shape[i][3];
        [a getBytesWithHandler:^(const void *b, NSInteger sz) { if (b != out[i]) memcpy(out[i], b, n * 2 < (size_t)sz ? n * 2 : (size_t)sz); }];
      }
    }
    if (ms) *ms = now_ms() - t0;
    return 0;
  }
}

void nm5_ane_free(nm5_ane *h) { if (h) { CFBridgingRelease(h->model); free(h); } }
