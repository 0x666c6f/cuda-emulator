// tex3DGrad with derivatives along the depth alone and the nearest level, through every half between two levels, with and without limits of the level. All texels of level l are 256 l, so that a
// read gives its level. This prints gb10.txt: the sides and the limits a line, and its 2,048 words, WORD*N for N alike.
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
constexpr int kReads = 2048;
struct Read {
  float dx[3], dy[3];
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  const float at = 0.375f;
  out[i] = tex3DGrad<float>(t, at, at, at, make_float4(r.dx[0], r.dx[1], r.dx[2], 0), make_float4(r.dy[0], r.dy[1], r.dy[2], 0));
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
  const int sides[][3] = {{8, 4, 64}, {64, 16, 8}, {5, 33, 19}};
  const float limits[][2] = {{0, 99}, {0.7f, 2.6f}, {1.5f, 1.5f}, {0.5f, 2.5f}, {127 / 256.0f, 2 + 127 / 256.0f}};
  for (const auto& side : sides) {
    int levels = 1;
    while (side[0] >> levels || side[1] >> levels || side[2] >> levels) levels++;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(side[0], side[1], side[2]), levels, 0), "cudaMallocMipmappedArray");
    for (int l = 0; l < levels; l++) {
      const auto of = [&](int k) { return side[k] >> l ? side[k] >> l : 1; };
      const int w = of(0), h = of(1), d = of(2);
      std::vector<float> texels((size_t)w * h * d, 256.0f * l);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 4, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (const auto& limit : limits) {
      // The longer derivative goes from 1/4 texel to 64 texels in steps of 1/256 of a power of two. The other one is 0, as long the other way, or a fourth of it.
      std::vector<Read> reads(kReads);
      memset(reads.data(), 0, kReads * sizeof(Read));
      for (int i = 0; i < kReads; i++) {
        const float d = ldexpf(1.0f + (i % 256) / 256.0f, i / 256 - 2) / side[2], sign = i % 3 ? 1.0f : -1.0f;
        const int kind = (i + i / 256) % 4; // another one for the same step of each power of two, so that every kind gets to the halves
        float &x = reads[i].dx[2], &y = reads[i].dy[2];
        if (kind == 0) x = sign * d;
        if (kind == 1) y = sign * d;
        if (kind == 2) x = d, y = -d;
        if (kind == 3) x = sign * d, y = d / 4;
      }
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
      t.normalizedCoords = 1, t.filterMode = cudaFilterModeLinear, t.mipmapFilterMode = cudaFilterModePoint, t.minMipmapLevelClamp = limit[0], t.maxMipmapLevelClamp = limit[1];
      CHANGE(reads, t);
      ok(cudaMemcpy(from, reads.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
      LAUNCH(read_all, kReads)(object, from, out, kReads);
      std::vector<unsigned> words(kReads);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      ok(cudaMemcpy(words.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      printf("%dx%dx%d/%g-%g", side[0], side[1], side[2], limit[0], limit[1]);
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
