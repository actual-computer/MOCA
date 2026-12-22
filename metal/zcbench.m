// Phase 4 (G): zero-copy / page-mapping audit.
// GPU read bandwidth of the same access pattern over differently backed buffers:
//   file  : read-only MAP_SHARED mmap of model.bin wrapped with newBufferWithBytesNoCopy (engine path)
//   anon  : anonymous mmap (16 KiB pages) wrapped NoCopy
//   mtl   : [newBufferWithLength: StorageModeShared] (driver-allocated)
//   priv  : StorageModePrivate (driver-allocated, GPU only)
// patterns: stream (contiguous span), chunks (random 3 MiB spans = one MoE expert, scattered over the span).
// Each with and without an MTLResidencySet attached to the queue (RS=1).
// usage: zcbench <model.bin> <span GiB> [iters]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

static const char *src =
    "#include <metal_stdlib>\n using namespace metal;\n"
    "kernel void rd(device const uint4 *a [[buffer(0)]], device uint *o [[buffer(1)]],\n"
    "  device const ulong *off [[buffer(2)]], constant uint &per [[buffer(3)]],\n"
    "  uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {\n"
    "  // chunk tg.y, 64 KiB slice tg.x\n"
    "  device const uint4 *p = a + off[tg.y] / 16 + (ulong)tg.x * 4096;\n"
    "  uint4 acc = 0;\n"
    "  for (uint i = t; i < 4096; i += 1024) acc ^= p[i];\n"
    "  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) o[t] = acc.x;\n"
    "}\n";

// SDK here is 14.2 (no MTLResidencySet headers); the OS (27) has the API, so declare what we call.
@protocol RSet <NSObject>
- (void)addAllocation:(id)a; - (void)commit; - (void)requestResidency; - (void)endResidency;
@end
@interface NSObject (RS)
- (id)newResidencySetWithDescriptor:(id)d error:(NSError **)e;
- (void)addResidencySet:(id)s; - (void)removeResidencySet:(id)s;
@end
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static id<MTLComputePipelineState> ps;
static id<MTLBuffer> outb;

static double run(id<MTLBuffer> b, size_t span, int chunks, int iters, const char *name, int rs) {
  // read ~8 GiB per command buffer
  size_t CH = 3u << 20, total = 8ull << 30; int n = (int)(total / CH);
  size_t nchunk_span = span / CH;
  id<MTLBuffer> offb = [dev newBufferWithLength:n * 8 options:MTLResourceStorageModeShared];
  uint64_t *off = offb.contents;
  srand(1);
  for (int i = 0; i < n; i++) off[i] = (uint64_t)(i % nchunk_span) * CH;
  if (chunks) for (int i = n - 1; i > 0; i--) { int j = (int)((((uint64_t)rand() << 16) ^ rand()) % (i + 1)); uint64_t t = off[i]; off[i] = off[j]; off[j] = t; }
  uint32_t per = (uint32_t)(CH / 65536);
  double best = 0, first = 0;
  for (int it = 0; it <= iters; it++) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:outb offset:0 atIndex:1]; [e setBuffer:offb offset:0 atIndex:2];
    [e setBytes:&per length:4 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(per, n, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { printf("%s rs=%d: cb error %s\n", name, rs, cb.error.localizedDescription.UTF8String); return 0; }
    double g = (double)n * CH / (cb.GPUEndTime - cb.GPUStartTime) / 1e9;
    if (it == 0) first = g; else if (g > best) best = g;
  }
  printf("%-5s rs=%d span %6.1f GiB %-6s first %6.1f GB/s  best %6.1f GB/s\n", name, rs, span / (double)(1ull << 30), chunks ? "chunks" : "stream", first, best);
  fflush(stdout);
  return best;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 3) return 1;
    dev = MTLCreateSystemDefaultDevice(); q = [dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
    ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    outb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    size_t span = (size_t)(atof(argv[2]) * (1ull << 30)) & ~(size_t)((3u << 20) - 1);
    int iters = argc > 3 ? atoi(argv[3]) : 5;
    const char *only = getenv("ONLY");
    // file
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    size_t fl = (size_t)st.st_size / 16384 * 16384; if (span > fl) span = fl / (3u << 20) * (3u << 20);
    void *map = mmap(NULL, fl, PROT_READ, MAP_SHARED, fd, 0);
    id<MTLBuffer> bf = [dev newBufferWithBytesNoCopy:map length:fl options:MTLResourceStorageModeShared deallocator:nil];
    NSMutableArray *bufs = [NSMutableArray array]; NSMutableArray *names = [NSMutableArray array];
    [bufs addObject:bf]; [names addObject:@"file"];
    if (!only || strstr(only, "anon")) {
      void *a = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
      memset(a, 1, span);
      [bufs addObject:[dev newBufferWithBytesNoCopy:a length:span options:MTLResourceStorageModeShared deallocator:nil]]; [names addObject:@"anon"];
    }
    if (!only || strstr(only, "super")) {   // try superpage-backed anonymous memory
      mach_vm_address_t sa = 0;
      kern_return_t kr = mach_vm_allocate(mach_task_self(), &sa, span, VM_FLAGS_ANYWHERE | VM_FLAGS_SUPERPAGE_SIZE_ANY);
      printf("mach_vm_allocate SUPERPAGE_SIZE_ANY: %s\n", kr == KERN_SUCCESS ? "ok" : mach_error_string(kr));
      if (kr == KERN_SUCCESS) { memset((void *)sa, 1, span);
        [bufs addObject:[dev newBufferWithBytesNoCopy:(void *)sa length:span options:MTLResourceStorageModeShared deallocator:nil]]; [names addObject:@"super"]; }
    }
    if (!only || strstr(only, "mtl")) {
      id<MTLBuffer> m = [dev newBufferWithLength:span options:MTLResourceStorageModeShared]; memset(m.contents, 1, span);
      [bufs addObject:m]; [names addObject:@"mtl"];
    }
    if (!only || strstr(only, "priv")) {
      id<MTLBuffer> m = [dev newBufferWithLength:span options:MTLResourceStorageModePrivate];
      id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl fillBuffer:m range:NSMakeRange(0, span) value:1]; [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
      [bufs addObject:m]; [names addObject:@"priv"];
    }
    // warm the file pages on the CPU (page cache) so first-touch measures GPU mapping, not disk
    volatile uint8_t s = 0; for (size_t o = 0; o < span; o += 16384) s ^= ((uint8_t *)map)[o];
    for (int r = 0; r < 2; r++) {
      id<RSet> set = nil;
      if (r) {
        id d = [NSClassFromString(@"MTLResidencySetDescriptor") new];
        set = [(id)dev newResidencySetWithDescriptor:d error:&err];
        if (!set) { printf("no residency set: %s\n", err.description.UTF8String); break; }
        for (id<MTLBuffer> b in bufs) [set addAllocation:b];
        [set commit]; [set requestResidency]; [(id)q addResidencySet:set];
      }
      for (NSUInteger i = 0; i < bufs.count; i++)
        for (int c = 0; c < 2; c++) run(bufs[i], span, c, iters, [names[i] UTF8String], r);
      if (set) { [(id)q removeResidencySet:set]; [set endResidency]; }
    }
  }
  return 0;
}
