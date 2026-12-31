// tex2Dgather of mipmapped arrays: from which level, through a view too, and which channel. lines.h has the textures and the fields of the output. On a GB10:
//   nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off mip_gather.cu -o mip_gather && ./mip_gather > gb10.txt
#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>

#include "lines.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef ASKED
#define ASKED(line) line // replay.cpp asks for wrong textures and channels with it
#endif
using namespace mip_gather;

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
template <class T>
__device__ T gather(cudaTextureObject_t t, float x, float y, int component) {
  switch (component) { // a constant of the instruction
    case 0: return tex2Dgather<T>(t, x, y, 0);
    case 1: return tex2Dgather<T>(t, x, y, 1);
    case 2: return tex2Dgather<T>(t, x, y, 2);
    default: return tex2Dgather<T>(t, x, y, 3);
  }
}
/* Numbers are turned into the whole ones that they are: a texel is one, and what is none becomes 0xFFFFFFFF. */
__global__ void read_all(cudaTextureObject_t t, const float* at, unsigned* out, int component, bool number, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (number) {
    const float4 v = gather<float4>(t, at[2 * i], at[2 * i + 1], component);
    const float each[4] = {v.x, v.y, v.z, v.w};
    for (int k = 0; k < 4; k++) out[4 * i + k] = each[k] >= 0 && each[k] < 16777216.0f && each[k] == (float)(int)each[k] ? (unsigned)(int)each[k] : 0xFFFFFFFFu;
  } else {
    const uint4 v = gather<uint4>(t, at[2 * i], at[2 * i + 1], component);
    out[4 * i] = v.x, out[4 * i + 1] = v.y, out[4 * i + 2] = v.z, out[4 * i + 3] = v.w;
  }
}
static void upload(const Line& l, cudaArray_t to, int level) {
  const int w = side(l.w, level), h = side(l.h, level);
  std::vector<unsigned> texels;
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int c = 0; c < l.channels; c++) {
        unsigned v = code(level, c, x, y);
        const float f = (float)v;
        if (l.number) memcpy(&v, &f, 4);
        texels.push_back(v);
      }
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  p.srcPtr = make_cudaPitchedPtr(texels.data(), (size_t)w * l.channels * 4, w, h), p.dstArray = to, p.extent = make_cudaExtent(w, h, 1), p.kind = cudaMemcpyHostToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
}
int main() {
  float* from = 0;
  unsigned* out = 0;
  ok(cudaMalloc((void**)&from, 2 * kReads * sizeof(float)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, 4 * kReads * sizeof(unsigned)), "cudaMalloc");
  int number = -1;
  for (const Line& line : lines()) {
    const Line l = ASKED(line);
    number++;
    const auto bits = [&](int c) { return c < l.channels ? 32 : 0; };
    const cudaChannelFormatDesc f = cudaCreateChannelDesc(bits(0), bits(1), bits(2), bits(3), l.number ? cudaChannelFormatKindFloat : cudaChannelFormatKindUnsigned);
    const cudaExtent size = make_cudaExtent(l.w, l.h, 0);
    const unsigned flags = l.flag ? cudaArrayTextureGather : 0;
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    of.resType = l.mipmap ? cudaResourceTypeMipmappedArray : cudaResourceTypeArray;
    const cudaError_t array = l.mipmap ? cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &f, size, l.levels, flags) : cudaMalloc3DArray(&of.res.array.array, &f, size, flags);
    if (array) {
      print(number, line, (int)array, 0, {});
      continue;
    }
    for (int level = 0; level < l.levels; level++) {
      cudaArray_t to = of.res.array.array;
      if (l.mipmap) ok(cudaGetMipmappedArrayLevel(&to, of.res.mipmap.mipmap, level), "cudaGetMipmappedArrayLevel");
      upload(l, to, level);
    }
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (auto& mode : t.addressMode) mode = l.wrap ? cudaAddressModeWrap : cudaAddressModeClamp;
    t.normalizedCoords = 1, t.filterMode = l.linear ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = l.between ? cudaFilterModeLinear : cudaFilterModePoint;
    t.mipmapLevelBias = l.bias, t.minMipmapLevelClamp = l.low, t.maxMipmapLevelClamp = l.high;
    cudaResourceViewDesc view;
    memset(&view, 0, sizeof view);
    const cudaResourceViewFormat formats[2][3] = {{cudaResViewFormatUnsignedInt1, cudaResViewFormatUnsignedInt2, cudaResViewFormatUnsignedInt4}, {cudaResViewFormatFloat1, cudaResViewFormatFloat2, cudaResViewFormatFloat4}};
    view.format = formats[l.number][l.channels / 2], view.width = l.w, view.height = l.h; // the size of the whole array, as CUDA wants it
    view.firstMipmapLevel = l.first < 0 ? 0 : l.first, view.lastMipmapLevel = l.first < 0 ? 0 : l.last;
    cudaTextureObject_t object = 0;
    const cudaError_t made = cudaCreateTextureObject(&object, &of, &t, l.first < 0 ? 0 : &view);
    std::vector<unsigned> words;
    if (!made) {
      words.resize(4 * kReads);
      ok(cudaMemcpy(from, places(l).data(), 2 * kReads * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_all, kReads)(object, from, out, l.component, l.number, kReads);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
    print(number, line, 0, (int)made, words);
    ok(l.mipmap ? cudaFreeMipmappedArray(of.res.mipmap.mipmap) : cudaFreeArray(of.res.array.array), "cudaFree of the array");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
