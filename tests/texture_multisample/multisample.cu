// multisample.cu: what the multisample forms of PTX, tex.2dms and tex.a2dms, give on a GB10 over the texture objects that CUDA makes (it
// makes no multisample array, see README.md): arrays of every kind, a mipmapped array, linear and pitched memory, formats read as
// elements and normalized, address and filter modes, over a grid of coordinates {c0, c1, c2, c3} inside and outside. tex.2dms takes
// {sample, x, y, -} and tex.a2dms {sample, layer, x, y}. A line has its number, the texture, the coordinates and the words of eight forms:
// 2dms.v4.f32, 2dms.v4.u32 with the resident predicate, 2dms.v4.f16, 2dms.v4.s32 with an offset, a2dms.v4.f32, a2dms.v4.u32 with the
// predicate, a2dms.v2.f16x2 and a2dms.v4.f32 with an offset and the predicate. This makes gb10.txt.xz.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#define FORMS 8
#define WORDS 5 // four words and the predicate, or 5a5a5a5a where the form has none
#ifdef __CUDACC__
#define LAUNCH(kernel, n) kernel<<<((n) + 63) / 64, 64>>>
#define MS_F32(shape, o, t, c)                                                                                                              \
  asm volatile("tex." shape ".v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"                                                    \
               : "=r"((o)[0]), "=r"((o)[1]), "=r"((o)[2]), "=r"((o)[3]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w))
#define MS_U32_RESIDENT(shape, o, t, c)                                                                                                     \
  asm volatile("{ .reg .pred p; tex." shape ".v4.u32.s32 {%0, %1, %2, %3}|p, [%5, {%6, %7, %8, %9}]; selp.u32 %4, 1, 0, p; }"          \
               : "=r"((o)[0]), "=r"((o)[1]), "=r"((o)[2]), "=r"((o)[3]), "=r"((o)[4]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w))
#define MS_F16(shape, o, t, c)                                                                                                              \
  asm volatile("{ .reg .f16 h<4>; tex." shape ".v4.f16.s32 {h0, h1, h2, h3}, [%2, {%3, %4, %5, %6}]; mov.b32 %0, {h0, h1}; mov.b32 %1, {h2, h3}; }" \
               : "=r"((o)[0]), "=r"((o)[1]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w))
#define MS_F16X2(shape, o, t, c)                                                                                                            \
  asm volatile("tex." shape ".v2.f16x2.s32 {%0, %1}, [%2, {%3, %4, %5, %6}];" : "=r"((o)[0]), "=r"((o)[1]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w))
#define MS_S32_OFFSET(shape, o, t, c, offset)                                                                                               \
  asm volatile("tex." shape ".v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;"                                                \
               : "=r"((o)[0]), "=r"((o)[1]), "=r"((o)[2]), "=r"((o)[3]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w), "r"(offset))
#define MS_F32_OFFSET_RESIDENT(shape, o, t, c, offset)                                                                                      \
  asm volatile("{ .reg .pred p; tex." shape ".v4.f32.s32 {%0, %1, %2, %3}|p, [%5, {%6, %7, %8, %9}], %10; selp.u32 %4, 1, 0, p; }"     \
               : "=r"((o)[0]), "=r"((o)[1]), "=r"((o)[2]), "=r"((o)[3]), "=r"((o)[4]) : "l"(t), "r"((c).x), "r"((c).y), "r"((c).z), "r"((c).w), "r"(offset))
#endif

__global__ void multisample(unsigned long long t, const int4* at, unsigned* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int4 c = at[i];
  unsigned* o = out + i * FORMS * WORDS;
  MS_F32("2dms", o, t, c);
  MS_U32_RESIDENT("2dms", o + WORDS, t, c);
  MS_F16("2dms", o + 2 * WORDS, t, c);
  MS_S32_OFFSET("2dms", o + 3 * WORDS, t, c, 0x21);
  MS_F32("a2dms", o + 4 * WORDS, t, c);
  MS_U32_RESIDENT("a2dms", o + 5 * WORDS, t, c);
  MS_F16X2("a2dms", o + 6 * WORDS, t, c);
  MS_F32_OFFSET_RESIDENT("a2dms", o + 7 * WORDS, t, c, -0x11);
}

static int line = 0;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static std::vector<int4> grid() {
  std::vector<int4> at;
  for (int c0 : {-1, 0, 1, 3})
    for (int c1 = -1; c1 <= 5; c1++)
      for (int c2 = -1; c2 <= 5; c2++)
        for (int c3 = -1; c3 <= 5; c3++) at.push_back(make_int4(c0, c1, c2, c3));
  // far layers and samples, with places inside
  for (int far : {6, 7, 8, 15, 16, 17, 255, 256, 1023, 1024, 2047, 2048, 4095, 4096, 65535, 65536, 1 << 20, 0x7fffffff, -2, -65536, int(0x80000000u)})
    for (int x : {0, 4})
      for (int y : {0, 2}) at.push_back(make_int4(0, far, x, y)), at.push_back(make_int4(far, 0, x, y));
  return at;
}
static void read_all(const char* what, cudaTextureObject_t t) {
  static const std::vector<int4> at = grid();
  const int n = int(at.size());
  int4* in = nullptr;
  unsigned* out = nullptr;
  ok(cudaMalloc((void**)&in, n * sizeof(int4)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, n * FORMS * WORDS * 4), "cudaMalloc");
  ok(cudaMemcpy(in, at.data(), n * sizeof(int4), cudaMemcpyHostToDevice), "cudaMemcpy");
  ok(cudaMemset(out, 0x5a, n * FORMS * WORDS * 4), "cudaMemset");
  LAUNCH(multisample, n)(t, in, out, n);
  ok(cudaDeviceSynchronize(), "multisample");
  std::vector<unsigned> v(n * FORMS * WORDS);
  ok(cudaMemcpy(v.data(), out, v.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
  for (int i = 0; i < n; i++) {
    printf("%d %s %d,%d,%d,%d", line++, what, at[i].x, at[i].y, at[i].z, at[i].w);
    for (int f = 0; f < FORMS; f++) {
      printf(" ");
      for (int w = 0; w < WORDS; w++) printf("%s%08x", w ? "," : "", v[(i * FORMS + f) * WORDS + w]);
    }
    printf("\n");
  }
  ok(cudaFree(in), "cudaFree");
  ok(cudaFree(out), "cudaFree");
}
// The bytes of texel number i: words of many kinds of float (NaNs, subnormals, signed zeros) for 4-byte channels, and counting bytes else.
static std::vector<unsigned char> texels(size_t count, size_t bytes, bool floats) {
  std::vector<unsigned char> b(count * bytes);
  static const unsigned special[] = {0x7fc00001u, 0xff812345u, 0x80000000u, 0x00000000u, 0x00000001u, 0x807fffffu, 0x7f800000u, 0x33800001u,
                                     0x387fe000u, 0x477ff000u, 0x477ff001u, 0xc77fefffu, 0x3f800000u, 0x40490fdbu, 0x38800000u, 0x33000000u};
  for (size_t i = 0; i < b.size(); i++) b[i] = (unsigned char)(i * 37 + 11);
  if (floats)
    for (size_t i = 0; i < b.size() / 4; i++) {
      const unsigned w = i % 3 ? special[(i * 7) % 16] : unsigned(0x3f800000u + (i << 13));
      memcpy(&b[4 * i], &w, 4);
    }
  return b;
}
static cudaTextureObject_t make(const cudaResourceDesc& r, cudaTextureFilterMode f, cudaTextureAddressMode m, int normalized, cudaTextureReadMode read,
                                int srgb = 0) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  t.addressMode[0] = t.addressMode[1] = t.addressMode[2] = m, t.filterMode = f, t.normalizedCoords = normalized, t.readMode = read, t.sRGB = srgb;
  t.borderColor[0] = 0.25f, t.borderColor[1] = -2, t.borderColor[2] = 7, t.borderColor[3] = 1;
  cudaTextureObject_t o = 0;
  ok(cudaCreateTextureObject(&o, &r, &t, nullptr), "cudaCreateTextureObject");
  return o;
}
static cudaArray_t array(const cudaChannelFormatDesc& d, cudaExtent e, unsigned flags) {
  cudaArray_t a = nullptr;
  ok(cudaMalloc3DArray(&a, &d, e, flags), "cudaMalloc3DArray");
  const size_t bytes = (d.x + d.y + d.z + d.w) / 8, w = e.width, h = e.height ? e.height : 1, z = e.depth ? e.depth : 1;
  const std::vector<unsigned char> b = texels(w * h * z, bytes, d.f == cudaChannelFormatKindFloat && d.x == 32);
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  p.srcPtr = make_cudaPitchedPtr((void*)b.data(), w * bytes, w, h), p.dstArray = a, p.extent = make_cudaExtent(w, h, z), p.kind = cudaMemcpyHostToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
  return a;
}
int main() {
  const cudaChannelFormatDesc f32x4 = cudaCreateChannelDesc<float4>();
  struct Kind {
    const char* name;
    cudaChannelFormatDesc d;
    cudaExtent e;
    unsigned flags;
    cudaTextureFilterMode filter;
    cudaTextureAddressMode mode;
    int normalized;
    cudaTextureReadMode read;
    int srgb;
  } kinds[] = {
      {"2d/f32x4/wrap", f32x4, {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeWrap, 0, cudaReadModeElementType, 0},
      {"2d/f32x4/border", f32x4, {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeBorder, 0, cudaReadModeElementType, 0},
      {"2d/f32x4/clamp/linear/normalized", f32x4, {5, 3, 0}, 0, cudaFilterModeLinear, cudaAddressModeClamp, 1, cudaReadModeElementType, 0},
      {"2d/f32x4/mirror/normalized", f32x4, {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeMirror, 1, cudaReadModeElementType, 0},
      {"2d/f32", cudaCreateChannelDesc<float>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"2d/u8x4/element", cudaCreateChannelDesc<uchar4>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"2d/u8x4/normalized", cudaCreateChannelDesc<uchar4>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeNormalizedFloat, 0},
      {"2d/u8x4/srgb", cudaCreateChannelDesc<uchar4>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeNormalizedFloat, 1},
      {"2d/s16x2/normalized", cudaCreateChannelDesc<short2>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeNormalizedFloat, 0},
      {"2d/s32x2", cudaCreateChannelDesc<int2>(), {5, 3, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"2d/f16x4", cudaCreateChannelDescHalf4(), {5, 3, 0}, 0, cudaFilterModeLinear, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"1d/f32x4", f32x4, {5, 0, 0}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"layered1d/f32x4", f32x4, {5, 0, 3}, cudaArrayLayered, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"layered2d/f32x4", f32x4, {5, 3, 3}, cudaArrayLayered, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"3d/f32x4", f32x4, {5, 3, 2}, 0, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"cubemap/f32x4", f32x4, {4, 4, 6}, cudaArrayCubemap, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"cubemap_layered/f32x4", f32x4, {4, 4, 12}, cudaArrayCubemap | cudaArrayLayered, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
      {"gather/f32x4", f32x4, {5, 3, 0}, cudaArrayTextureGather, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType, 0},
  };
  for (const Kind& k : kinds) {
    const cudaArray_t a = array(k.d, k.e, k.flags);
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeArray, r.res.array.array = a;
    const cudaTextureObject_t o = make(r, k.filter, k.mode, k.normalized, k.read, k.srgb);
    read_all(k.name, o);
    ok(cudaDestroyTextureObject(o), "destroy");
    ok(cudaFreeArray(a), "cudaFreeArray");
  }
  { // a mipmapped array of 8 by 4 and three levels, each level its own texels
    cudaMipmappedArray_t m = nullptr;
    ok(cudaMallocMipmappedArray(&m, &f32x4, make_cudaExtent(8, 4, 0), 3, 0), "cudaMallocMipmappedArray");
    for (unsigned level = 0; level < 3; level++) {
      cudaArray_t a = nullptr;
      ok(cudaGetMipmappedArrayLevel(&a, m, level), "cudaGetMipmappedArrayLevel");
      const size_t w = 8 >> level, h = 4 >> level;
      std::vector<unsigned char> b = texels(w * h + level * 3, 16, true);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr((void*)(b.data() + level * 48), w * 16, w, h), p.dstArray = a, p.extent = make_cudaExtent(w, h, 1), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m;
    const cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType);
    read_all("mipmap/f32x4", o);
    ok(cudaDestroyTextureObject(o), "destroy");
    ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
  }
  { // mipmapped arrays of other kinds and of one level
    struct Mip {
      const char* name;
      cudaExtent e;
      unsigned flags, levels;
    } mips[] = {{"mipmap/2d/one_level", {5, 3, 0}, 0, 1}, {"mipmap/1d", {8, 0, 0}, 0, 3}, {"mipmap/layered2d", {8, 4, 3}, cudaArrayLayered, 2},
                {"mipmap/3d", {8, 4, 2}, 0, 2}, {"mipmap/cubemap", {4, 4, 6}, cudaArrayCubemap, 2}};
    for (const Mip& k : mips) {
      cudaMipmappedArray_t m = nullptr;
      ok(cudaMallocMipmappedArray(&m, &f32x4, k.e, k.levels, k.flags), "cudaMallocMipmappedArray");
      cudaArray_t a = nullptr;
      ok(cudaGetMipmappedArrayLevel(&a, m, 0), "cudaGetMipmappedArrayLevel");
      const size_t w = k.e.width, h = k.e.height ? k.e.height : 1, z = k.e.depth ? k.e.depth : 1;
      std::vector<unsigned char> b = texels(w * h * z, 16, true);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr((void*)b.data(), w * 16, w, h), p.dstArray = a, p.extent = make_cudaExtent(w, h, z), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = m;
      const cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType);
      read_all(k.name, o);
      ok(cudaDestroyTextureObject(o), "destroy");
      ok(cudaFreeMipmappedArray(m), "cudaFreeMipmappedArray");
    }
  }
  { // pitched and linear memory
    void* mem = nullptr;
    size_t pitch = 0;
    ok(cudaMallocPitch(&mem, &pitch, 5 * 16, 3), "cudaMallocPitch");
    const std::vector<unsigned char> b = texels(15, 16, true);
    ok(cudaMemcpy2D(mem, pitch, b.data(), 80, 80, 3, cudaMemcpyHostToDevice), "cudaMemcpy2D");
    cudaResourceDesc r;
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = mem, r.res.pitch2D.desc = f32x4, r.res.pitch2D.width = 5, r.res.pitch2D.height = 3,
    r.res.pitch2D.pitchInBytes = pitch;
    cudaTextureObject_t o = make(r, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType);
    read_all("pitch2d/f32x4", o);
    ok(cudaDestroyTextureObject(o), "destroy");
    memset(&r, 0, sizeof r);
    r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = mem, r.res.linear.desc = f32x4, r.res.linear.sizeInBytes = 80;
    o = make(r, cudaFilterModePoint, cudaAddressModeClamp, 0, cudaReadModeElementType);
    read_all("linear/f32x4", o);
    ok(cudaDestroyTextureObject(o), "destroy");
    ok(cudaFree(mem), "cudaFree");
  }
  printf("%d end\n", line++);
  return 0;
}
