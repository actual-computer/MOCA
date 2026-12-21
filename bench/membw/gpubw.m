// GPU sustained read bandwidth via Metal compute (comparison path for ROOFLINE.md).
// usage: gpubw [GiB=8] [iters=10]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

static const char *src =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void rd(device const uint4 *a [[buffer(0)]], device uint *o [[buffer(1)]],\n"
    "               constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]],\n"
    "               uint gsz [[threads_per_grid]]) {\n"
    "  uint4 acc = 0;\n"
    "  for (uint i = gid; i < n; i += gsz) acc ^= a[i];\n"
    "  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) o[gid & 1023] = acc.x;\n"
    "}\n";

int main(int argc, char **argv) {
  @autoreleasepool {
    double gib = argc > 1 ? atof(argv[1]) : 8;
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    size_t bytes = (size_t)(gib * (1ull << 30));
    // Metal caps single-buffer size; split into chunks.
    size_t maxb = dev.maxBufferLength, chunk = bytes < maxb ? bytes : (maxb & ~(size_t)0xffff);
    int nb = (int)((bytes + chunk - 1) / chunk);
    NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
    for (int i = 0; i < nb; i++) {
      size_t b = (i == nb - 1) ? bytes - chunk * (nb - 1) : chunk;
      id<MTLBuffer> m = [dev newBufferWithLength:b options:MTLResourceStorageModeShared];
      memset(m.contents, 1, b);
      [bufs addObject:m];
    }
    id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSUInteger tg = ps.maxTotalThreadsPerThreadgroup, grid = 40 * 64 * tg; // oversubscribe 40 cores
    double best = 0, sum = 0;
    for (int it = 0; it <= iters; it++) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:ps];
      for (id<MTLBuffer> m in bufs) {
        uint32_t n = (uint32_t)(m.length / 16);
        [e setBuffer:m offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e setBytes:&n length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      }
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      double dt = cb.GPUEndTime - cb.GPUStartTime, gbs = bytes / dt / 1e9;
      if (it > 0) { sum += gbs; if (gbs > best) best = gbs; }
    }
    printf("gpu=%s bytes=%zu best=%.1f GB/s mean=%.1f GB/s\n", dev.name.UTF8String, bytes, best, sum / iters);
  }
  return 0;
}
