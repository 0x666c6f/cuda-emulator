// tex3DLod at the eight corners of a volume without a filter between texels: one texel of each of two levels, or of the nearest one, where the place is past the edge on all three sides. This prints
// gb10.txt: the sides, the address mode and the level a line, and its 64 words, eight for each corner.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(reads, t, inward) // the replay puts its faults here
#endif
constexpr int kReads = 64;
__global__ void read_all(cudaTextureObject_t t, const float4* reads, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = tex3DLod<float>(t, reads[i].x, reads[i].y, reads[i].z, reads[i].w);
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
int main() {
  float4* from = 0;
  float* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(float4)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float)), "cudaMalloc");
  const int sides[][3] = {{16, 8, 12}, {9, 17, 11}};
  const cudaTextureAddressMode W = cudaAddressModeWrap, C = cudaAddressModeClamp, M = cudaAddressModeMirror, B = cudaAddressModeBorder;
  const struct {
    const char* name;
    cudaTextureAddressMode of[3];
  } modes[] = {{"wrap", {W, W, W}}, {"mirror", {M, M, M}}, {"border", {B, B, B}}, {"clamp", {C, C, C}}, {"wrap-mirror-border", {W, M, B}}, {"border-wrap-clamp", {B, W, C}}};
  const struct {
    const char* name;
    float level;
    int smaller;
    cudaTextureFilterMode filter;
  } levels[] = {{"0.375", 0.375f, 1, cudaFilterModeLinear}, {"0.5", 0.5f, 1, cudaFilterModeLinear}, {"1.625", 1.625f, 2, cudaFilterModeLinear}, {"nearest-1", 1, 1, cudaFilterModePoint}};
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
        // Of the eight reads at a corner six are past it on all three sides, one is on it and one is inside. Up to 31/64 of a texel of the smaller level away, or up to 62/64, which is two texels of the larger one.
        std::vector<float4> reads(kReads);
        float inward[kReads][3]; // one texel of the smaller level away from the corner
        for (int i = 0; i < kReads; i++) {
          float at[3];
          for (int k = 0; k < 3; k++) {
            const int far = i >> (3 + k) & 1, n = side[k] >> of.smaller, kind = i % 8;
            const float by = kind == 3 ? 0 : (1 + (i * (7 + 4 * k) + 5 * k) % 31) / 64.0f * (1 + i % 2) * (kind == 6 ? -1 : 1);
            at[k] = far ? 1 + by / n : -by / n, inward[i][k] = (far ? -1.0f : 1.0f) / n;
          }
          reads[i] = make_float4(at[0], at[1], at[2], of.level);
        }
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (int k = 0; k < 3; k++) t.addressMode[k] = mode.of[k];
        t.normalizedCoords = 1, t.filterMode = cudaFilterModePoint, t.mipmapFilterMode = of.filter, t.maxMipmapLevelClamp = 99, t.borderColor[0] = -5000;
        CHANGE(reads, t, inward);
        (void)inward;
        ok(cudaMemcpy(from, reads.data(), kReads * sizeof(float4), cudaMemcpyHostToDevice), "cudaMemcpy");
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
