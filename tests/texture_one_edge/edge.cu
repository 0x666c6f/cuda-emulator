// tex3DLod without a filter between texels where the place is past the edge on one side of the volume alone: one texel of each of two levels, or of the nearest one. This prints gb10.txt: the sides,
// the side that is passed, its address mode and the level a line, and its 32 words.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(reads, t, axis) // the replay puts its faults here
#endif
constexpr int kReads = 32;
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
  const struct {
    const char* name;
    cudaTextureAddressMode here, elsewhere; // the mode of the side that is passed, and of the two others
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
    for (int axis = 0; axis < 3; axis++)
      for (const auto& mode : modes)
        for (const auto& of : levels) {
          // One side is passed by less than two texels of the smaller level, before the first texel and after the last in turn. The other two stay between.
          std::vector<float4> reads(kReads);
          for (int i = 0; i < kReads; i++) {
            float at[3];
            for (int k = 0; k < 3; k++) {
              const int n = side[k] >> of.smaller;
              const float by = (1 + i * 11 % 31) / 64.0f * (1 << i / 2 % 3);
              at[k] = k != axis ? ((i * 5 + k * 3) % n + 0.375f) / n : i % 2 ? 1 + by / n : -by / n;
            }
            reads[i] = make_float4(at[0], at[1], at[2], of.level);
          }
          cudaTextureDesc t;
          memset(&t, 0, sizeof t);
          for (int k = 0; k < 3; k++) t.addressMode[k] = k == axis ? mode.here : mode.elsewhere;
          t.normalizedCoords = 1, t.filterMode = cudaFilterModePoint, t.mipmapFilterMode = of.filter, t.maxMipmapLevelClamp = 99, t.borderColor[0] = -5000;
          CHANGE(reads, t, axis);
          ok(cudaMemcpy(from, reads.data(), kReads * sizeof(float4), cudaMemcpyHostToDevice), "cudaMemcpy");
          cudaTextureObject_t object = 0;
          ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
          LAUNCH(read_all, kReads)(object, from, out, kReads);
          std::vector<unsigned> words(kReads);
          ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
          ok(cudaMemcpy(words.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
          ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
          printf("%dx%dx%d/%s/%s/%s", side[0], side[1], side[2], axis == 0 ? "width" : axis == 1 ? "height" : "depth", mode.name, of.name);
          for (const unsigned word : words) printf(" %08x", word);
          printf("\n");
        }
    ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
