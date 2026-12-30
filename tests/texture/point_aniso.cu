// What maxAnisotropy does to a read without a filter between texels, and which textures may be seamless. This makes point_aniso.txt on a GB10: a digest a line,
// of 512 reads for each way to read, filter and step between levels.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

constexpr int kReads = 512;
static unsigned state = 5;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
enum Shape { LINE, LINES, PLANE, PLANES, VOLUME, CUBE, CUBES, PITCH, LINEAR };
constexpr const char* kShapes[] = {"line", "lines", "plane", "planes", "volume", "cube", "cubes", "pitch", "linear"};
struct Format {
  const char* name;
  int bits;
  cudaChannelFormatKind kind;
  bool fraction, srgb;
};
constexpr Format kFormats[] = {{"f32", 32, cudaChannelFormatKindFloat, false, false},    {"f16", 16, cudaChannelFormatKindFloat, false, false},
                               {"unorm8", 8, cudaChannelFormatKindUnsigned, true, false}, {"snorm8", 8, cudaChannelFormatKindSigned, true, false},
                               {"unorm16", 16, cudaChannelFormatKindUnsigned, true, false}, {"snorm16", 16, cudaChannelFormatKindSigned, true, false},
                               {"srgb", 8, cudaChannelFormatKindUnsigned, true, true},    {"u8", 8, cudaChannelFormatKindUnsigned, false, false},
                               {"s16", 16, cudaChannelFormatKindSigned, false, false},    {"u32", 32, cudaChannelFormatKindUnsigned, false, false},
                               {"s32", 32, cudaChannelFormatKindSigned, false, false}};
enum Way { NO_LEVEL, LEVEL, GRADIENT, GATHER };
struct Read {
  float x, y, z, level, d;
  int layer;
};
template <class T>
__device__ T read(cudaTextureObject_t t, int shape, int way, const Read& q) {
  const float2 a = make_float2(q.d, 0), b = make_float2(0, q.d);
  const float4 wide = make_float4(q.d, 0, 0, 0), high = make_float4(0, q.d, 0, 0);
  switch (shape) {
    case LINE: return way == NO_LEVEL ? tex1D<T>(t, q.x) : way == LEVEL ? tex1DLod<T>(t, q.x, q.level) : tex1DGrad<T>(t, q.x, q.d, 0.0f);
    case LINES: return way == NO_LEVEL ? tex1DLayered<T>(t, q.x, q.layer) : way == LEVEL ? tex1DLayeredLod<T>(t, q.x, q.layer, q.level) : tex1DLayeredGrad<T>(t, q.x, q.layer, q.d, 0.0f);
    case PLANE:
    case PITCH: return way == NO_LEVEL ? tex2D<T>(t, q.x, q.y) : way == LEVEL ? tex2DLod<T>(t, q.x, q.y, q.level) : way == GRADIENT ? tex2DGrad<T>(t, q.x, q.y, a, b) : tex2Dgather<T>(t, q.x, q.y, 1);
    case PLANES: return way == NO_LEVEL ? tex2DLayered<T>(t, q.x, q.y, q.layer) : way == LEVEL ? tex2DLayeredLod<T>(t, q.x, q.y, q.layer, q.level) : tex2DLayeredGrad<T>(t, q.x, q.y, q.layer, a, b);
    case VOLUME: return way == NO_LEVEL ? tex3D<T>(t, q.x, q.y, q.z) : way == LEVEL ? tex3DLod<T>(t, q.x, q.y, q.z, q.level) : tex3DGrad<T>(t, q.x, q.y, q.z, wide, high);
    case CUBE: return way == NO_LEVEL ? texCubemap<T>(t, q.x, q.y, 1.0f) : way == LEVEL ? texCubemapLod<T>(t, q.x, q.y, 1.0f, q.level) : texCubemapGrad<T>(t, q.x, q.y, 1.0f, wide, high);
    default: return way == NO_LEVEL ? texCubemapLayered<T>(t, q.x, q.y, 1.0f, q.layer) : way == LEVEL ? texCubemapLayeredLod<T>(t, q.x, q.y, 1.0f, q.layer, q.level) : texCubemapLayeredGrad<T>(t, q.x, q.y, 1.0f, q.layer, wide, high);
  }
}
__global__ void read_all(cudaTextureObject_t t, const Read* reads, uint4* out, int shape, int way, int n, bool whole) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (whole) out[i] = read<uint4>(t, shape, way, reads[i]);
  else {
    const float4 v = read<float4>(t, shape, way, reads[i]);
    out[i] = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w));
  }
}
struct Texels {
  cudaResourceDesc of;
  cudaArray_t array = 0;
  cudaMipmappedArray_t levels = 0;
  void* memory = 0;
  Texels(int shape, const Format& f, bool mipmap) {
    memset(&of, 0, sizeof of);
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.bits, f.bits, f.bits, f.bits, f.kind);
    const size_t texel = f.bits / 2;
    if (shape == PITCH || shape == LINEAR) {
      size_t pitch = 0;
      ok(cudaMallocPitch(&memory, &pitch, 16 * texel, 16), "cudaMallocPitch");
      const std::vector<unsigned char> v = bytes(pitch * 16, f);
      ok(cudaMemcpy(memory, v.data(), v.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
      if (shape == LINEAR) of.resType = cudaResourceTypeLinear, of.res.linear.devPtr = memory, of.res.linear.desc = c, of.res.linear.sizeInBytes = v.size();
      else of.resType = cudaResourceTypePitch2D, of.res.pitch2D.devPtr = memory, of.res.pitch2D.desc = c, of.res.pitch2D.width = of.res.pitch2D.height = 16, of.res.pitch2D.pitchInBytes = pitch;
      return;
    }
    const bool layered = shape == LINES || shape == PLANES || shape == CUBES, cube = shape == CUBE || shape == CUBES;
    const int h = shape == LINE || shape == LINES ? 0 : 16, d = shape == VOLUME ? 16 : shape == CUBE ? 6 : shape == CUBES ? 12 : layered ? 3 : 0;
    const unsigned flags = (layered ? cudaArrayLayered : 0) | (cube ? cudaArrayCubemap : 0) | (shape == PLANE && !mipmap ? cudaArrayTextureGather : 0);
    if (mipmap) ok(cudaMallocMipmappedArray(&levels, &c, make_cudaExtent(16, h, d), 4, flags), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(16, h, d), flags), "cudaMalloc3DArray");
    if (mipmap) of.resType = cudaResourceTypeMipmappedArray, of.res.mipmap.mipmap = levels;
    else of.resType = cudaResourceTypeArray, of.res.array.array = array;
    for (int l = 0; l < (mipmap ? 4 : 1); l++) {
      const size_t w = 16 >> l, high = h ? h >> l : 1, deep = shape == VOLUME ? d >> l : d ? d : 1;
      std::vector<unsigned char> v = bytes(w * high * deep * texel, f);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = array;
      if (mipmap) ok(cudaGetMipmappedArrayLevel(&p.dstArray, levels, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(v.data(), w * texel, w, high), p.extent = make_cudaExtent(w, high, deep), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
  }
  ~Texels() {
    if (levels) ok(cudaFreeMipmappedArray(levels), "cudaFreeMipmappedArray");
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (memory) ok(cudaFree(memory), "cudaFree");
  }
  /* Any bits, NaN and infinity too. A third of the numbers is subnormal or zero. */
  static std::vector<unsigned char> bytes(size_t n, const Format& f) {
    std::vector<unsigned char> v(n);
    for (unsigned char& byte : v) byte = (unsigned char)draw(256);
    const size_t size = f.bits / 8;
    for (size_t i = 0; f.kind == cudaChannelFormatKindFloat && i < n; i += size) {
      if (draw(3)) continue;
      v[i + size - 1] &= size == 4 ? 0x80 : 0x83;
      if (size == 4) v[i + 2] &= 0x7F;
    }
    return v;
  }
};
int main() {
  Read* from = 0;
  uint4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(uint4)), "cudaMalloc");
  int number = 0;
  for (int shape = LINE; shape <= LINEAR; shape++) // only a cubemap may be seamless
    for (int mipmap = 0; mipmap < (shape >= PITCH ? 1 : 2); mipmap++)
      for (int seamless = 0; seamless < 2; seamless++) {
        const Texels texels(shape, kFormats[0], mipmap);
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        t.normalizedCoords = 1, t.seamlessCubemap = seamless;
        cudaTextureObject_t object = 0;
        const cudaError_t e = cudaCreateTextureObject(&object, &texels.of, &t, 0);
        printf("%d %s/%s/%s error-%d\n", number++, kShapes[shape], mipmap ? "mipmap" : "one", seamless ? "seamless" : "apart", (int)e);
        if (e == cudaSuccess) ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      }
  for (int shape = LINE; shape <= PITCH; shape++)
    for (const Format& f : kFormats)
      for (int mipmap = 0; mipmap < (shape == PITCH ? 1 : 2); mipmap++)
        for (int unit = mipmap || shape == CUBE || shape == CUBES; unit < 2; unit++) {
          const Texels texels(shape, f, mipmap);
          const bool cube = shape == CUBE || shape == CUBES, whole = f.kind != cudaChannelFormatKindFloat && !f.fraction;
          std::vector<Read> all(kReads);
          for (Read& r : all) {
            for (float* at : {&r.x, &r.y, &r.z}) {
              const float v = (float)draw(65536) / 65536;
              *at = cube ? v * 2 - 1 : unit ? v * 1.25f - 0.125f : v * 17;
            }
            r.level = (float)draw(1024) / 256, r.layer = (int)draw(3);
            const float part = 1 + (float)draw(256) / 256;
            r.d = ldexpf(part, -(int)draw(7) - 1);
          }
          ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
          for (const unsigned limit : {0u, 1u, 2u, 16u}) {
            unsigned long long digest = 14695981039346656037ull;
            for (int kind = 0; kind < (mipmap ? 8 : 2); kind++) {
              if (whole && kind & 1) continue; // CUDA has no filter for whole numbers
              cudaTextureDesc t;
              memset(&t, 0, sizeof t);
              t.normalizedCoords = unit, t.readMode = f.fraction ? cudaReadModeNormalizedFloat : cudaReadModeElementType, t.sRGB = f.srgb;
              t.filterMode = kind & 1 ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = kind & 2 ? cudaFilterModeLinear : cudaFilterModePoint;
              t.disableTrilinearOptimization = kind >> 2, t.maxAnisotropy = limit, t.maxMipmapLevelClamp = 9;
              for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
              cudaTextureObject_t object = 0;
              ok(cudaCreateTextureObject(&object, &texels.of, &t, 0), "cudaCreateTextureObject");
              for (int way = NO_LEVEL; way <= (shape == PLANE && !mipmap ? GATHER : GRADIENT); way++) {
                if (way == GRADIENT && limit > 1 && (!unit || whole || shape == LINE)) continue; // the emulator stops there
                LAUNCH(read_all, kReads)(object, from, out, shape, way, kReads, whole);
                ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
                std::vector<unsigned> words(kReads * 4);
                ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
                for (const unsigned word : words)
                  for (int i = 0; i < 4; i++) digest = (digest ^ (word >> 8 * i & 255)) * 1099511628211ull;
              }
              ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
            }
            printf("%d %s/%s/%s/%s/%u %016llx\n", number++, kShapes[shape], f.name, mipmap ? "mipmap" : "one", unit ? "unit" : "texels", limit, digest);
          }
        }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
