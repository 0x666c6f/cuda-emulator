// Where a GB10 puts the samples of a gradient read, and what weights they have, for gradients along the axes. This makes aniso_samples.txt, and
// with ANISO_DIAGONAL, at any angle, aniso_diagonal.txt, a
// digest of 512 reads a line; the emulator has only some of these reads, and aniso_samples.cpp replays them.   aniso_samples [LINE]: that line's weights too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aniso_samples.h"

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
__global__ void read_weights(cudaTextureObject_t t, const Read* reads, float* out, int texture, int form, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 v = form == LINE ? tex1DGrad<float4>(t, q.at[0], q.dx[0], q.dy[0]) : form == PLANE ? tex2DGrad<float4>(t, q.at[0], q.at[1], dx, dy) : tex2DLayeredGrad<float4>(t, q.at[0], q.at[1], i % 2, dx, dy);
  float* const to = out + kNumbers * i + 4 * texture;
  to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = v.w;
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  int number = 0;
  Read* from = 0;
  float* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * kNumbers * sizeof(float)), "cudaMalloc");
  for (int shape = 0; shape < kShapeCount; shape++) {
    const Shape& s = kShapes[shape];
    const std::vector<Read> r = reads(shape);
    ok(cudaMemcpy(from, r.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    cudaMipmappedArray_t mipmap[kTextures];
    for (int t = 0; t < kTextures; t++) {
      ok(cudaMallocMipmappedArray(&mipmap[t], &c, make_cudaExtent(s.w, s.h, s.d), s.levels, s.d ? cudaArrayLayered : 0), "cudaMallocMipmappedArray");
      for (int l = 0; l < s.levels; l++) {
        const size_t w = extent(s.w, l), h = extent(s.h, l), d = s.d ? s.d : 1;
        std::vector<float> texels(w * h * d * 4);
        for (size_t i = 0; i < texels.size(); i++) texels[i] = texel(t, (int)(i % 4), (int)(i / 4 % w), (int)(i / 4 / w % h));
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap[t], l), "cudaGetMipmappedArrayLevel");
        p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 16, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      }
    }
    for (int way = 0; way < 4; way++)
      for (int limit = 0; limit < kLimitCount; limit++) {
        for (int t = 0; t < kTextures; t++) {
          cudaResourceDesc of;
          memset(&of, 0, sizeof of);
          of.resType = cudaResourceTypeMipmappedArray, of.res.mipmap.mipmap = mipmap[t];
          cudaTextureDesc d;
          memset(&d, 0, sizeof d);
          for (int i = 0; i < 3; i++) d.addressMode[i] = way & 2 ? cudaAddressModeWrap : cudaAddressModeClamp;
          d.normalizedCoords = 1, d.maxAnisotropy = kLimits[limit], d.maxMipmapLevelClamp = 99;
          d.filterMode = way & 1 ? cudaFilterModeLinear : cudaFilterModePoint, d.mipmapFilterMode = cudaFilterModePoint;
          cudaTextureObject_t object = 0;
          ok(cudaCreateTextureObject(&object, &of, &d, 0), "cudaCreateTextureObject");
          read_weights<<<(kReads + 255) / 256, 256>>>(object, from, out, t, s.form, kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        }
        std::vector<float> weights(kReads * kNumbers);
        ok(cudaMemcpy(weights.data(), out, weights.size() * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (number == only)
          for (size_t i = 0; i < weights.size(); i++) printf("%.9g%c", weights[i], i % kNumbers == kNumbers - 1 ? '\n' : ' ');
        printf("%d %s/%s/%s/%u %016llx\n", number++, s.name, way & 1 ? "linear" : "point", way & 2 ? "wrap" : "clamp", kLimits[limit], digest(weights));
      }
    for (int t = 0; t < kTextures; t++) ok(cudaFreeMipmappedArray(mipmap[t]), "cudaFreeMipmappedArray");
  }
  return 0;
}
