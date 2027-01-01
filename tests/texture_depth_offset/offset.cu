// tex.level.3d without a filter between texels and with an offset along the depth, which PTX has and C++ does not: one texel of each of two levels, or of the nearest one. This prints gb10.txt: the
// sides, the address mode of the depth and the level a line, and its 64 words.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(reads, t, depth) // the replay puts its faults here
#endif
constexpr int kReads = 64;
struct Read {
  float at[3], level;
  int offset[3];
};
#ifdef __CUDACC__
__device__ float texel(cudaTextureObject_t t, const Read& r) {
  float o[4];
  asm volatile("tex.level.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %11};"
               : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
               : "l"(t), "f"(r.at[0]), "f"(r.at[1]), "f"(r.at[2]), "f"(r.level), "r"(r.offset[0]), "r"(r.offset[1]), "r"(r.offset[2]));
  return o[0];
}
#else
static float texel(cudaTextureObject_t t, const Read& r); // C++ has no offset: the replay asks the emulator for it
#endif
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = texel(t, reads[i]);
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
  const int sides[][3] = {{16, 8, 12}, {9, 17, 11}};
  const struct {
    const char* name;
    cudaTextureAddressMode here, elsewhere; // the mode of the depth, and of the two other sides
  } modes[] = {{"wrap", cudaAddressModeWrap, cudaAddressModeMirror}, {"mirror", cudaAddressModeMirror, cudaAddressModeWrap}, {"border", cudaAddressModeBorder, cudaAddressModeClamp}, {"clamp", cudaAddressModeClamp, cudaAddressModeBorder}};
  const struct {
    const char* name;
    float level;
    int smaller;
    cudaTextureFilterMode filter;
  } levels[] = {{"0.375", 0.375f, 1, cudaFilterModeLinear}, {"1.625", 1.625f, 2, cudaFilterModeLinear}, {"nearest-1", 1, 1, cudaFilterModePoint}};
  for (const auto& side : sides) {
    const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray;
    ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(side[0], side[1], side[2]), 4, 0), "cudaMallocMipmappedArray");
    unsigned state = 1;
    for (int l = 0; l < 4; l++) {
      const auto of = [&](int k) { return side[k] >> l ? side[k] >> l : 1; };
      const int w = of(0), h = of(1), d = of(2);
      std::vector<float> texels((size_t)w * h * d);
      for (float& texel : texels) state = state * 1664525u + 1013904223u, texel = 4096.0f * l + (state >> 20); // 0 to 4095, and the level
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      ok(cudaGetMipmappedArrayLevel(&p.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), w * 4, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    for (const auto& mode : modes)
      for (const auto& of : levels) {
        // The place itself is in the volume. The offset, -8 to 7 slices, leaves it there or takes it past the first or the last slice; the width and the height stay between.
        std::vector<Read> reads(kReads);
        for (int i = 0; i < kReads; i++) {
          for (int k = 0; k < 3; k++) {
            const int n = side[k] >> of.smaller;
            reads[i].at[k] = ((i * 5 + k * 3 + i / 16) % n + 0.375f) / n, reads[i].offset[k] = k == 2 ? i % 16 - 8 : 0;
          }
          reads[i].level = of.level;
        }
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (int k = 0; k < 3; k++) t.addressMode[k] = k == 2 ? mode.here : mode.elsewhere;
        t.normalizedCoords = 1, t.filterMode = cudaFilterModePoint, t.mipmapFilterMode = of.filter, t.maxMipmapLevelClamp = 99, t.borderColor[0] = -5000;
        CHANGE(reads, t, side[2] >> of.smaller);
        ok(cudaMemcpy(from, reads.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
        cudaTextureObject_t object = 0;
        ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
        LAUNCH(read_all, kReads)(object, from, out, kReads);
        std::vector<unsigned> words(kReads);
        ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        ok(cudaMemcpy(words.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        printf("%dx%dx%d/%s/%s", side[0], side[1], side[2], mode.name, of.name);
        for (const unsigned word : words) printf(" %08x", word);
        printf("\n");
      }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
