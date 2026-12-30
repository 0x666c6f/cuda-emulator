// Reads with a linear filter at the corners of seamless cubemaps with NaN and infinite texels. This makes gb10.txt: the words of each read.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include "corner.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

__global__ void read_all(cudaTextureObject_t t, const corner::Direction* p, float4* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = texCubemapLod<float4>(t, p[i].at[0], p[i].at[1], p[i].at[2], 0.0f);
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
int main() {
  const std::vector<corner::Direction> all = corner::directions();
  const int n = (int)all.size();
  corner::Direction* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, n * sizeof(corner::Direction)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, n * sizeof(float4)), "cudaMalloc");
  ok(cudaMemcpy(from, all.data(), n * sizeof(corner::Direction), cudaMemcpyHostToDevice), "cudaMemcpy");
  for (int half = 0; half < 2; half++)
    for (int marked = 0; marked < 6; marked++) {
      const int size = half ? 2 : 4;
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(8 * size, 8 * size, 8 * size, 8 * size, cudaChannelFormatKindFloat);
      std::vector<unsigned char> texels(corner::kTexels * 4 * size);
      for (int i = 0; i < corner::kTexels * 4; i++) {
        const int at = i / 4, k = corner::kSide;
        const uint32_t v = corner::texel(marked, at / (k * k), at % k, at / k % k, i % 4);
        const uint16_t h = corner::half_of(v);
        memcpy(&texels[i * size], half ? (const void*)&h : (const void*)&v, size);
      }
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeMipmappedArray;
      ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(corner::kSide, corner::kSide, 6), 1, cudaArrayCubemap), "cudaMallocMipmappedArray");
      cudaMemcpy3DParms m;
      memset(&m, 0, sizeof m);
      ok(cudaGetMipmappedArrayLevel(&m.dstArray, r.res.mipmap.mipmap, 0), "cudaGetMipmappedArrayLevel");
      m.srcPtr = make_cudaPitchedPtr(texels.data(), corner::kSide * 4 * size, corner::kSide, corner::kSide);
      m.extent = make_cudaExtent(corner::kSide, corner::kSide, 6), m.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      t.normalizedCoords = 1, t.filterMode = cudaFilterModeLinear, t.seamlessCubemap = 1;
      for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
      LAUNCH(read_all, n)(object, from, out, n);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      std::vector<uint32_t> words(n * 4);
      ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
      for (int i = 0; i < n; i++) printf("%s %d %d %08x %08x %08x %08x\n", half ? "fp16" : "fp32", marked, i, words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
    }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
