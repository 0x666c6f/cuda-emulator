// Derivatives so large that the level lies far over the last one, and a level bias that brings it back between the levels. All texels of level l are 256 l and
// both filters are linear, so that a read gives its level in 1/256. This prints gb10.txt: a function and a bias a line, and its 1,024 words, WORD*N for N alike.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(reads, t) // the replay puts its faults here
#endif
constexpr int kReads = 1024, kSide = 64, kLevels = 7;
enum Form { LINE, LINES, PLANE, PLANES, VOLUME, kForms };
const char* const kNames[] = {"tex1DGrad", "tex1DLayeredGrad", "tex2DGrad", "tex2DLayeredGrad", "tex3DGrad"};
struct Read {
  float dx, dy;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float* out, int form, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  const float at = 0.375f, no = 0;
  switch (form) {
    case LINE: out[i] = tex1DGrad<float>(t, at, r.dx, r.dy); break;
    case LINES: out[i] = tex1DLayeredGrad<float>(t, at, 1, r.dx, r.dy); break;
    case PLANE: out[i] = tex2DGrad<float>(t, at, at, make_float2(r.dx, no), make_float2(no, r.dy)); break;
    case PLANES: out[i] = tex2DLayeredGrad<float>(t, at, at, 1, make_float2(r.dx, no), make_float2(no, r.dy)); break;
    default: out[i] = tex3DGrad<float>(t, at, at, at, make_float4(r.dx, no, no, no), make_float4(no, no, r.dy, no));
  }
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
int main() {
  Read* from = 0;
  float* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float)), "cudaMalloc");
  for (int form = 0; form < kForms; form++) {
    const bool layered = form == LINES || form == PLANES, flat = form == LINE || form == LINES;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(kSide, flat ? 0 : kSide, layered ? 2 : form == VOLUME ? kSide : 0), kLevels, layered ? cudaArrayLayered : 0), "cudaMallocMipmappedArray");
    for (int l = 0; l < kLevels; l++) {
      const int w = kSide >> l, h = flat ? 1 : w, d = form == VOLUME ? w : layered ? 2 : 1;
      std::vector<float> texels((size_t)w * h * d, 256.0f * l);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 4, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (const float bias : {-9.5f, -11.37f, -13.0f, -14.5f}) {
      // The longer derivative goes from 1 to 2^64 in steps of 1/16 of a power of two, for a level from 6 to 70. The other one is 0, a fourth of it, or as long.
      std::vector<Read> reads(kReads);
      for (int i = 0; i < kReads; i++) {
        const float d = ldexpf(1.0f + (i % 16) / 16.0f, i / 16), sign = i % 3 ? 1.0f : -1.0f;
        reads[i] = i % 4 == 0 ? Read{sign * d, 0} : i % 4 == 1 ? Read{d, sign * d / 4} : i % 4 == 2 ? Read{d / 4, sign * d} : Read{sign * d, d};
      }
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
      t.normalizedCoords = 1, t.filterMode = t.mipmapFilterMode = cudaFilterModeLinear, t.maxMipmapLevelClamp = 99, t.mipmapLevelBias = bias;
      CHANGE(reads, t);
      ok(cudaMemcpy(from, reads.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
      LAUNCH(read_all, kReads)(object, from, out, form, kReads);
      std::vector<unsigned> words(kReads);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      ok(cudaMemcpy(words.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      printf("%s/%g", kNames[form], bias);
      for (int i = 0, n; i < kReads; i += n) {
        for (n = 1; i + n < kReads && words[i + n] == words[i];) n++;
        printf(n > 1 ? " %08x*%d" : " %08x", words[i], n);
      }
      printf("\n");
    }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
