// Layered planes with mipmap levels and normalizedCoords = 0, which cudaCreateTextureObject does not refuse: what it answers, what cudaGetTextureObjectTextureDesc gives back, and what is read, next
// to the same with normalizedCoords = 1. Then textures that it refuses, and what is left in the object. A line each.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef MODE_OF
#define MODE_OF(mode) mode // replay.cpp puts others in their place
#define NORMALIZED(n) n
#endif

constexpr int kWidth = 8, kHeight = 6, kLayers = 3, kReads = 1024;
constexpr cudaTextureObject_t kBefore = 0x5A5A1234; // in the object before each call
struct Read {
  float x, y, level;
  int layer;
};
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float* out, int mipmap, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  out[i] = mipmap ? tex2DLayeredLod<float>(t, r.x, r.y, r.layer, r.level) : tex2DLayered<float>(t, r.x, r.y, r.layer);
}
struct Planes { // a mipmapped array, or without levels a plain one
  cudaResourceDesc desc;
  Planes(int levels, cudaChannelFormatDesc f) {
    memset(&desc, 0, sizeof desc);
    const cudaExtent size = make_cudaExtent(kWidth, kHeight, kLayers);
    if (levels) desc.resType = cudaResourceTypeMipmappedArray, ok(cudaMallocMipmappedArray(&desc.res.mipmap.mipmap, &f, size, levels, cudaArrayLayered), "cudaMallocMipmappedArray");
    else desc.resType = cudaResourceTypeArray, ok(cudaMalloc3DArray(&desc.res.array.array, &f, size, cudaArrayLayered), "cudaMalloc3DArray");
    for (int l = 0; l < (levels ? levels : 1); l++) {
      const int w = kWidth >> l, h = kHeight >> l;
      std::vector<float> texels;
      for (int layer = 0; layer < kLayers; layer++)
        for (int i = 0; i < w * h; i++) texels.push_back((float)(1 + i + 64 * layer + 256 * l) * 1.0625f); // each its own
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = desc.res.array.array;
      if (levels) ok(cudaGetMipmappedArrayLevel(&p.dstArray, desc.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), w * sizeof(float), w, h), p.extent = make_cudaExtent(w, h, kLayers), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
  }
  ~Planes() {
    if (desc.resType == cudaResourceTypeArray) ok(cudaFreeArray(desc.res.array.array), "cudaFreeArray");
    else ok(cudaFreeMipmappedArray(desc.res.mipmap.mipmap), "cudaFreeMipmappedArray");
  }
};
static cudaTextureDesc texture(int normalized, int mode, int filter, int mip_filter) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (auto& m : t.addressMode) m = (cudaTextureAddressMode)mode;
  t.filterMode = (cudaTextureFilterMode)filter, t.mipmapFilterMode = (cudaTextureFilterMode)mip_filter;
  t.normalizedCoords = normalized, t.maxMipmapLevelClamp = 9, t.borderColor[0] = -7;
  return t;
}
static unsigned long long digest(const void* p, size_t bytes) {
  unsigned long long h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; i++) h = (h ^ ((const unsigned char*)p)[i]) * 1099511628211ull;
  return h;
}
/* The digests of reads in shares of a side and of reads in texels, the same places for each texture. */
static void reads(cudaTextureObject_t object, int mipmap) {
  static Read* from = 0;
  static float* out = 0;
  if (!from) ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc"), ok(cudaMalloc((void**)&out, kReads * sizeof(float)), "cudaMalloc");
  for (int texels = 0; texels < 2; texels++) {
    state = 2026;
    std::vector<Read> all(kReads);
    for (Read& r : all) {
      r.x = (float)((int)draw(3 * 512) - 512) / 512, r.y = (float)((int)draw(3 * 512) - 512) / 512; // a side before the texture to a side after it
      if (texels) r.x *= kWidth, r.y *= kHeight;
      r.level = (float)draw(9) / 4, r.layer = (int)draw(kLayers);
    }
    std::vector<float> got(kReads);
    ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    LAUNCH(read_all, kReads)(object, from, out, mipmap, kReads);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    ok(cudaMemcpy(got.data(), out, kReads * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
    printf(" %016llx", digest(got.data(), kReads * sizeof(float)));
  }
}
static int capture() {
  const cudaChannelFormatDesc number = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat), whole = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  const char *const modes[] = {"wrap", "clamp", "mirror", "border"}, *const filters[] = {"point", "linear"};
  for (int kind = 0; kind < 4; kind++) { // three levels, one, three seen through a view of the second, and an array without levels
    const char* const kinds[] = {"levels3", "levels1", "view1-1of3", "array"};
    const Planes planes(kind == 1 ? 1 : kind == 3 ? 0 : 3, number);
    cudaResourceViewDesc view;
    memset(&view, 0, sizeof view);
    view.format = cudaResViewFormatFloat1, view.width = kWidth, view.height = kHeight, view.depth = kLayers, view.firstMipmapLevel = view.lastMipmapLevel = 1, view.lastLayer = kLayers - 1;
    for (int mode = 0; mode < 4; mode++)
      for (int filter = 0; filter < 2; filter++)
        for (int mip_filter = 0; mip_filter < (kind ? 1 : 2); mip_filter++)
          for (const int normalized : {0, 1, 2}) {
            const cudaTextureDesc t = texture(NORMALIZED(normalized), MODE_OF(mode), filter, mip_filter);
            cudaTextureObject_t object = kBefore;
            const cudaError_t e = cudaCreateTextureObject(&object, &planes.desc, &t, kind == 2 ? &view : 0);
            printf("%s/%s/%s-%s/normalized%d error %d last %d %s", kinds[kind], modes[mode], filters[filter], filters[mip_filter], normalized, (int)e, (int)cudaGetLastError(),
                   object == kBefore ? "kept" : object ? "object" : "zero");
            if (!e) {
              cudaTextureDesc back;
              memset(&back, 0x55, sizeof back);
              ok(cudaGetTextureObjectTextureDesc(&back, object), "cudaGetTextureObjectTextureDesc");
              printf(" back %d,%d,%d,%d,%d,%d", back.normalizedCoords, (int)back.addressMode[0], (int)back.addressMode[1], (int)back.addressMode[2], (int)back.filterMode, (int)back.mipmapFilterMode);
              reads(object, kind != 3);
              ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
            }
            printf("\n");
          }
  }
  const Planes planes(3, number), words(3, whole);
  const char* const wrong[] = {"address9", "filter9", "mipfilter9", "readmode-float", "linear-u32", "readmode-u32", "seamless", "view-width", "view-levels", "no-levels", "no-array"};
  const cudaTextureDesc good = texture(0, cudaAddressModeClamp, 1, 1);
  cudaTextureObject_t living = 0;
  ok(cudaCreateTextureObject(&living, &planes.desc, &good, 0), "cudaCreateTextureObject");
  for (int which = 0; which < 11; which++)
    for (const int normalized : {0, 1}) {
      cudaTextureDesc t = texture(normalized, cudaAddressModeClamp, which == 4, 0);
      cudaResourceDesc r = which == 4 || which == 5 ? words.desc : planes.desc;
      cudaResourceViewDesc v;
      memset(&v, 0, sizeof v);
      v.format = cudaResViewFormatFloat1, v.width = kWidth + (which == 7), v.height = kHeight, v.depth = kLayers, v.firstMipmapLevel = 2 * (which == 8), v.lastMipmapLevel = 1, v.lastLayer = kLayers - 1;
      if (which == 0) t.addressMode[0] = (cudaTextureAddressMode)9;
      if (which == 1) t.filterMode = (cudaTextureFilterMode)9;
      if (which == 2) t.mipmapFilterMode = (cudaTextureFilterMode)9;
      if (which == 3 || which == 5) t.readMode = cudaReadModeNormalizedFloat;
      if (which == 6) t.seamlessCubemap = 1;
      if (which == 9) r.res.mipmap.mipmap = 0;
      if (which == 10) memset(&r, 0, sizeof r); // cudaResourceTypeArray
      cudaTextureObject_t object = kBefore;
      const cudaError_t e = cudaCreateTextureObject(&object, &r, &t, which == 7 || which == 8 ? &v : 0);
      const cudaError_t last = cudaGetLastError();
      printf("refused/%s/normalized%d error %d last %d then %d %s\n", wrong[which], normalized, (int)e, (int)last, (int)cudaGetLastError(), object == kBefore ? "kept" : object ? "object" : "zero");
      if (!e) ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
  printf("living"); // the texture that was made before the refused ones
  reads(living, 1);
  printf("\n");
  ok(cudaDestroyTextureObject(living), "cudaDestroyTextureObject");
  return 0;
}
#ifdef __CUDACC__
int main() { return capture(); }
#endif
