// Runs the cases of cases.h and prints a digest of the words of each. On a GB10 this makes golden.txt; on the emulator, with
// emulator.cpp around it, CTest compares.   capture [CASE]: with a number, the words of that case.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "fetch.cuh"
#include "cases.h"

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

static void ok(cudaError_t e, const char* what, int c) {
  if (e == cudaSuccess) return;
  printf("case %d: %s: error %d\n", c, what, (int)e);
  exit(3);
}
static unsigned long long digest(const void* p, size_t bytes) {
  unsigned long long h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < bytes; i++) h = (h ^ ((const unsigned char*)p)[i]) * 0x100000001B3ull;
  return h;
}

struct Object {
  cudaTextureObject_t id = 0;
  cudaArray_t array = 0;
  cudaMipmappedArray_t mipmap = 0;
  void* memory = 0;
  cudaError_t error = cudaSuccess;
};
static Object make(const Case& c, int number) {
  Object o;
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(c.bits, c.channels > 1 ? c.bits : 0, c.channels > 2 ? c.bits : 0, c.channels > 3 ? c.bits : 0, (cudaChannelFormatKind)c.kind);
  const size_t texel = c.channels * c.bits / 8;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = (cudaResourceType)c.resource;
  if (c.resource == cudaResourceTypeLinear || c.resource == cudaResourceTypePitch2D) {
    ok(cudaMalloc(&o.memory, c.texels.size()), "cudaMalloc", number);
    ok(cudaMemcpy(o.memory, c.texels.data(), c.texels.size(), cudaMemcpyHostToDevice), "cudaMemcpy", number);
    if (c.resource == cudaResourceTypeLinear) {
      r.res.linear.devPtr = o.memory, r.res.linear.desc = f, r.res.linear.sizeInBytes = c.texels.size();
    } else {
      r.res.pitch2D.devPtr = o.memory, r.res.pitch2D.desc = f, r.res.pitch2D.width = c.w, r.res.pitch2D.height = c.h, r.res.pitch2D.pitchInBytes = c.pitch;
    }
  } else {
    const cudaExtent size = make_cudaExtent(c.w, c.h, c.d);
    if (c.resource == cudaResourceTypeArray) {
      ok(cudaMalloc3DArray(&o.array, &f, size, c.flags), "cudaMalloc3DArray", number);
      r.res.array.array = o.array;
    } else {
      ok(cudaMallocMipmappedArray(&o.mipmap, &f, size, c.levels, c.flags), "cudaMallocMipmappedArray", number);
      r.res.mipmap.mipmap = o.mipmap;
    }
    size_t at = 0;
    for (int l = 0; l < c.levels; l++) {
      cudaArray_t to = o.array;
      if (o.mipmap) ok(cudaGetMipmappedArrayLevel(&to, o.mipmap, l), "cudaGetMipmappedArrayLevel", number);
      const size_t w = side(c.w, l), h = side(c.h, l), d = stacked(c) ? c.d : side(c.d, l);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr((void*)(c.texels.data() + at), w * texel, w, h);
      p.dstArray = to, p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D", number);
      at += w * h * d * texel;
    }
  }
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = (cudaTextureAddressMode)c.address[i];
  for (int i = 0; i < 4; i++) t.borderColor[i] = c.border[i];
  t.filterMode = (cudaTextureFilterMode)c.filter, t.readMode = (cudaTextureReadMode)c.read, t.sRGB = c.srgb;
  t.normalizedCoords = c.normalized, t.seamlessCubemap = c.seamless, t.mipmapFilterMode = (cudaTextureFilterMode)c.mip_filter;
  t.mipmapLevelBias = c.bias, t.minMipmapLevelClamp = c.low, t.maxMipmapLevelClamp = c.high;
  o.error = cudaCreateTextureObject(&o.id, &r, &t, 0);
  return o;
}
static void release(Object& o, int number) {
  if (o.id) ok(cudaDestroyTextureObject(o.id), "cudaDestroyTextureObject", number);
  if (o.array) ok(cudaFreeArray(o.array), "cudaFreeArray", number);
  if (o.mipmap) ok(cudaFreeMipmappedArray(o.mipmap), "cudaFreeMipmappedArray", number);
  if (o.memory) ok(cudaFree(o.memory), "cudaFree", number);
}

int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  for (int number = 0; number < kCases; number++) {
    if (only >= 0 && number != only) continue;
    const Case c = make_case(number);
    Object o = make(c, number);
    if (o.error) {
      printf("%d %s error %d\n", number, c.name, (int)o.error);
      release(o, number);
      continue;
    }
    const int n = (int)c.queries.size();
    const size_t bytes = c.types ? (size_t)n * kTypeBytes : (size_t)n * 16;
    Query* q = 0;
    unsigned* out = 0;
    ok(cudaMalloc((void**)&q, n * sizeof(Query)), "cudaMalloc", number);
    ok(cudaMalloc((void**)&out, bytes), "cudaMalloc", number);
    ok(cudaMemcpy(q, c.queries.data(), n * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy", number);
    if (c.types) LAUNCH(read_types, n)(o.id, q, (unsigned char*)out, n);
    else if (c.number) LAUNCH(read_all<float4>, n)(o.id, q, out, c.op, c.sparse, n);
    else if (c.kind == cudaChannelFormatKindSigned) LAUNCH(read_all<int4>, n)(o.id, q, out, c.op, c.sparse, n);
    else LAUNCH(read_all<uint4>, n)(o.id, q, out, c.op, c.sparse, n);
    std::vector<unsigned char> host(bytes);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize", number);
    ok(cudaMemcpy(host.data(), out, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy", number);
    if (only >= 0 && !c.types)
      for (int i = 0; i < n; i++) {
        const unsigned* w = (const unsigned*)host.data() + 4 * (size_t)i;
        printf("%d %08x %08x %08x %08x\n", i, w[0], w[1], w[2], w[3]);
      }
    printf("%d %s %016llx\n", number, c.name, digest(host.data(), bytes));
    release(o, number);
    ok(cudaFree(q), "cudaFree", number);
    ok(cudaFree(out), "cudaFree", number);
  }
  return 0;
}
