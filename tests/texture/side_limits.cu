// Whether a GB10 makes and binds textures at the limits of their sides, one over them, and with two long sides: the errors of both calls, no reads.
// This makes side_limits.txt.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "side_limits.h"
using namespace side_limits;

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
int main() {
  for (int i = 0; i < kSizeCount; i++) {
    const Size& s = kSizes[i];
    const auto n = [&](int c) { return c < s.channels ? s.bits : 0; };
    const cudaChannelFormatDesc f = {n(0), n(1), n(2), n(3), cudaChannelFormatKindUnsigned};
    const cudaExtent e = make_cudaExtent(s.width, s.height, s.depth);
    const size_t texel = s.channels * s.bits / 8;
    cudaArray_t array = 0;
    cudaMipmappedArray_t mipmap = 0;
    void* memory = 0;
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    cudaError_t made = cudaSuccess;
    if (s.resource == ARRAY) made = cudaMalloc3DArray(&array, &f, e, s.flags), r.resType = cudaResourceTypeArray, r.res.array.array = array;
    if (s.resource == MIPMAP) made = cudaMallocMipmappedArray(&mipmap, &f, e, 2, s.flags), r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
    if (s.resource == PITCH) {
      ok(cudaMalloc(&memory, s.pitch * s.height), "cudaMalloc");
      r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = f, r.res.pitch2D.width = s.width, r.res.pitch2D.height = s.height, r.res.pitch2D.pitchInBytes = s.pitch;
    }
    if (s.resource == LINEAR) {
      ok(cudaMalloc(&memory, s.width * texel), "cudaMalloc");
      r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = memory, r.res.linear.desc = f, r.res.linear.sizeInBytes = s.width * texel;
    }
    printf("%d %s/%zux%zux%zu/%dx%d", i, s.name, s.width, s.height, s.depth, s.channels, s.bits);
    if (s.pitch) printf("/pitch%zu", s.pitch);
    if (made != cudaSuccess) {
      printf(" not-made-error-%d\n", (int)made);
      continue;
    }
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    t.normalizedCoords = s.resource == MIPMAP || s.flags & CUBE;
    for (int k = 0; k < 3; k++) t.addressMode[k] = cudaAddressModeClamp;
    cudaTextureObject_t object = 0;
    const cudaError_t bound = cudaCreateTextureObject(&object, &r, &t, 0);
    printf(bound == cudaSuccess ? " bound\n" : " not-bound-error-%d\n", (int)bound);
    if (bound == cudaSuccess) ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    if (memory) ok(cudaFree(memory), "cudaFree");
  }
  return 0;
}
