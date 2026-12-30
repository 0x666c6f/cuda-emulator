// tex2Dgather with normalizedCoords = 0 from arrays with several mipmap levels, next to the same with normalizedCoords = 1 and to arrays with one level or none. A line for each texture: the
// answer, and the digests of reads at places in shares of a side and at places in texels.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef NORMALIZED
#define NORMALIZED(n) n // replay.cpp puts others in their place
#define MODE_OF(mode) mode
#endif

constexpr int kReads = 1024;
struct Read {
  float x, y;
  int channel;
};
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
template <class T>
__global__ void read_all(cudaTextureObject_t t, const Read* reads, T* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = tex2Dgather<T>(t, reads[i].x, reads[i].y, reads[i].channel);
}
struct Kind { // an array, and the levels of a view; levels 0 is an array without any, and first -1 is no view
  const char* name;
  int levels, first, last;
};
const Kind kKinds[] = {{"array", 0, -1, 0}, {"levels1", 1, -1, 0}, {"levels3", 3, -1, 0}, {"view0-1of3", 3, 0, 1}, {"view1-2of3", 3, 1, 2}};
struct Texel {
  const char* name;
  int bits, channels;
  cudaChannelFormatKind kind;
  cudaTextureReadMode read;
  cudaResourceViewFormat view;
};
const Texel kTexels[] = {{"f32x4", 32, 4, cudaChannelFormatKindFloat, cudaReadModeElementType, cudaResViewFormatFloat4},
                         {"f16x2", 16, 2, cudaChannelFormatKindFloat, cudaReadModeElementType, cudaResViewFormatHalf2},
                         {"un8x4", 8, 4, cudaChannelFormatKindUnsigned, cudaReadModeNormalizedFloat, cudaResViewFormatUnsignedChar4},
                         {"u32x1", 32, 1, cudaChannelFormatKindUnsigned, cudaReadModeElementType, cudaResViewFormatUnsignedInt1}};
static int capture() {
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  const int sizes[][2] = {{12, 20}, {33, 7}};
  const char* const modes[] = {"wrap", "clamp", "mirror", "border"};
  for (const auto& size : sizes)
    for (const Texel& f : kTexels)
      for (const Kind& k : kKinds) {
        const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.bits, f.channels > 1 ? f.bits : 0, f.channels > 2 ? f.bits : 0, f.channels > 2 ? f.bits : 0, f.kind);
        const size_t texel = f.bits / 8 * f.channels;
        cudaResourceDesc of;
        memset(&of, 0, sizeof of);
        of.resType = k.levels ? cudaResourceTypeMipmappedArray : cudaResourceTypeArray;
        const cudaExtent whole = make_cudaExtent(size[0], size[1], 0);
        if (k.levels) ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &c, whole, k.levels, cudaArrayTextureGather), "cudaMallocMipmappedArray");
        else ok(cudaMalloc3DArray(&of.res.array.array, &c, whole, cudaArrayTextureGather), "cudaMalloc3DArray");
        state = 819;
        for (int l = 0; l < (k.levels ? k.levels : 1); l++) {
          const size_t w = size[0] >> l, h = size[1] >> l;
          std::vector<unsigned char> texels(w * h * texel);
          for (size_t i = 0; i < texels.size(); i++) texels[i] = (unsigned char)(draw(256) & (f.kind == cudaChannelFormatKindFloat && i % 2 ? 0xBB : 0xFF)); // no NaN and no infinity
          cudaMemcpy3DParms p;
          memset(&p, 0, sizeof p);
          p.dstArray = of.res.array.array;
          if (k.levels) ok(cudaGetMipmappedArrayLevel(&p.dstArray, of.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
          p.srcPtr = make_cudaPitchedPtr(texels.data(), w * texel, w, h), p.extent = make_cudaExtent(w, h, 1), p.kind = cudaMemcpyHostToDevice;
          ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
        }
        cudaResourceViewDesc view;
        memset(&view, 0, sizeof view);
        view.format = f.view, view.width = size[0], view.height = size[1], view.firstMipmapLevel = k.first < 0 ? 0 : k.first, view.lastMipmapLevel = k.last;
        for (int mode = 0; mode < 4; mode++)
          for (int normalized = 0; normalized < 2; normalized++) {
            cudaTextureDesc t;
            memset(&t, 0, sizeof t);
            for (auto& m : t.addressMode) m = (cudaTextureAddressMode)MODE_OF(mode);
            t.readMode = f.read, t.normalizedCoords = NORMALIZED(normalized), t.maxMipmapLevelClamp = 9;
            for (int i = 0; i < 4; i++) t.borderColor[i] = 0.25f * (float)(i + 1);
            cudaTextureObject_t object = 0;
            const cudaError_t e = cudaCreateTextureObject(&object, &of, &t, k.first < 0 ? 0 : &view);
            printf("%s/%dx%d/%s/%s/normalized%d error %d", k.name, size[0], size[1], f.name, modes[mode], normalized, (int)e);
            for (int texels = 0; texels < 2 && !e; texels++) {
              state = 2028;
              std::vector<Read> all(kReads);
              for (Read& r : all) { // from a side before the texture to a side after it
                r.x = (float)((int)draw(3 * 512) - 512) / 512, r.y = (float)((int)draw(3 * 512) - 512) / 512, r.channel = (int)draw(4);
                if (texels) r.x *= (float)size[0], r.y *= (float)size[1];
              }
              ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
              if (f.kind == cudaChannelFormatKindUnsigned && f.read == cudaReadModeElementType) LAUNCH(read_all<uint4>, kReads)(object, from, (uint4*)out, kReads);
              else LAUNCH(read_all<float4>, kReads)(object, from, out, kReads);
              ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
              std::vector<unsigned char> got(kReads * sizeof(float4));
              ok(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost), "cudaMemcpy");
              unsigned long long h = 14695981039346656037ull;
              for (const unsigned char byte : got) h = (h ^ byte) * 1099511628211ull;
              printf(" %016llx", h);
            }
            printf("\n");
            if (!e) ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
          }
        if (k.levels) ok(cudaFreeMipmappedArray(of.res.mipmap.mipmap), "cudaFreeMipmappedArray");
        else ok(cudaFreeArray(of.res.array.array), "cudaFreeArray");
      }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main() { return capture(); }
#endif
