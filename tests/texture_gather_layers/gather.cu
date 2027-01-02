// gather.cu: tld4 of PTX on layered 2D arrays, cubemaps and layered cubemaps (tld4.{r,g,b,a}.{a2d,cube,acube}.v4.{f32,u32,s32}.f32), which CUDA C
// has no function for: the four texels that a linear filter would blend, one channel of each. Arrays of float4, uchar4 read as normalized floats,
// uint4 and short4; address modes clamp, wrap, mirror and border, coordinates in texels and normalized ones, layers inside and outside, and on
// cubemaps directions over every face, its edges and corners, with and without seamlessCubemap. A line has its number, what is read, and the
// four words. This makes gb10.txt.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include <vector>

struct Read {
  float x, y, z; // a2d: x, y in texels or normalized; cube: the direction
  int layer;
};
#ifdef __CUDACC__
#define LAUNCH(kernel, n) kernel<<<((n) + 63) / 64, 64>>>
#define TLD4(shape, kind, c, out, t, r) tld4_##shape##_##kind##_##c(out, t, r)
#define ASM4(name, op, reg, coords)                                                                                                          \
  __device__ __forceinline__ void name(uint4* out, unsigned long long t, const Read& r) {                                                   \
    unsigned a, b, c, d;                                                                                                                        \
    asm volatile(op " {%0, %1, %2, %3}, [%4, " coords "];" : "=" reg(a), "=" reg(b), "=" reg(c), "=" reg(d) : "l"(t), "r"(r.layer), "f"(r.x), "f"(r.y), "f"(r.z)); \
    *out = make_uint4(a, b, c, d);                                                                                                              \
  }
#define ALL(shape, coords)                                                                                                                      \
  ASM4(tld4_##shape##_f32_0, "tld4.r." #shape ".v4.f32.f32", "r", coords) ASM4(tld4_##shape##_f32_1, "tld4.g." #shape ".v4.f32.f32", "r", coords) \
  ASM4(tld4_##shape##_f32_2, "tld4.b." #shape ".v4.f32.f32", "r", coords) ASM4(tld4_##shape##_f32_3, "tld4.a." #shape ".v4.f32.f32", "r", coords) \
  ASM4(tld4_##shape##_u32_0, "tld4.r." #shape ".v4.u32.f32", "r", coords) ASM4(tld4_##shape##_u32_1, "tld4.g." #shape ".v4.u32.f32", "r", coords) \
  ASM4(tld4_##shape##_u32_2, "tld4.b." #shape ".v4.u32.f32", "r", coords) ASM4(tld4_##shape##_u32_3, "tld4.a." #shape ".v4.u32.f32", "r", coords) \
  ASM4(tld4_##shape##_s32_0, "tld4.r." #shape ".v4.s32.f32", "r", coords) ASM4(tld4_##shape##_s32_1, "tld4.g." #shape ".v4.s32.f32", "r", coords) \
  ASM4(tld4_##shape##_s32_2, "tld4.b." #shape ".v4.s32.f32", "r", coords) ASM4(tld4_##shape##_s32_3, "tld4.a." #shape ".v4.s32.f32", "r", coords)
ALL(a2d, "{%5, %6, %7, %7}")
ALL(cube, "{%6, %7, %8, %8}")
ALL(acube, "{%5, %6, %7, %8}")
#endif

enum Kind { F32, U32, S32 };
template <int Shape>
__global__ void gather(unsigned long long t, const Read* reads, uint4* out, int n, int kind, int component) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read r = reads[i];
  uint4 v;
#define ONE(shape)                                                                                                                              \
  switch (kind * 4 + component) {                                                                                                              \
    case 0: TLD4(shape, f32, 0, &v, t, r); break;                                                                                               \
    case 1: TLD4(shape, f32, 1, &v, t, r); break;                                                                                               \
    case 2: TLD4(shape, f32, 2, &v, t, r); break;                                                                                               \
    case 3: TLD4(shape, f32, 3, &v, t, r); break;                                                                                               \
    case 4: TLD4(shape, u32, 0, &v, t, r); break;                                                                                               \
    case 5: TLD4(shape, u32, 1, &v, t, r); break;                                                                                               \
    case 6: TLD4(shape, u32, 2, &v, t, r); break;                                                                                               \
    case 7: TLD4(shape, u32, 3, &v, t, r); break;                                                                                               \
    case 8: TLD4(shape, s32, 0, &v, t, r); break;                                                                                               \
    case 9: TLD4(shape, s32, 1, &v, t, r); break;                                                                                               \
    case 10: TLD4(shape, s32, 2, &v, t, r); break;                                                                                              \
    default: TLD4(shape, s32, 3, &v, t, r); break;                                                                                              \
  }
  if (Shape == 0) { ONE(a2d) }
  else if (Shape == 1) { ONE(cube) }
  else { ONE(acube) }
  out[i] = v;
}

static int line = 0;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
// A texel word of channel c at (x, y) of layer or face l, in the bits of each format
static unsigned texel_code(int l, int y, int x, int c) { return unsigned(l * 37 + y * 11 + x * 3 + c * 61) & 255u; }

struct Format {
  const char* name;
  cudaChannelFormatDesc desc;
  int bytes;
  cudaTextureReadMode mode;
  int kind;
};
static void fill(const Format& f, int w, int h, int layers, std::vector<unsigned char>* bytes) {
  bytes->assign(size_t(w) * h * layers * f.bytes, 0);
  for (int l = 0; l < layers; l++)
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++)
        for (int c = 0; c < 4; c++) {
          const unsigned v = texel_code(l, y, x, c);
          unsigned char* at = bytes->data() + ((size_t(l) * h + y) * w + x) * f.bytes + c * (f.bytes / 4);
          if (f.bytes == 16 && f.kind == F32) {
            const float g = float(v) * 0.25f - 20.0f;
            memcpy(at, &g, 4);
          } else if (f.bytes == 16) {
            const unsigned u = v * 0x01010101u;
            memcpy(at, &u, 4);
          } else if (f.bytes == 8) {
            const short s = short((v << 8) | v) ; // signed 16 bits of both halves
            memcpy(at, &s, 2);
          } else {
            *at = (unsigned char)v;
          }
        }
}
static void run(int shape, const char* what, const Format& f, int w, int layers, unsigned flags, cudaTextureAddressMode mode, bool normalized, bool seamless,
                const std::vector<Read>& reads) {
  const int h = w;
  cudaArray_t a = nullptr;
  ok(cudaMalloc3DArray(&a, &f.desc, make_cudaExtent(w, h, layers), flags), "cudaMalloc3DArray");
  std::vector<unsigned char> bytes;
  fill(f, w, h, layers, &bytes);
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  p.srcPtr = make_cudaPitchedPtr(bytes.data(), size_t(w) * f.bytes, w, h), p.dstArray = a, p.extent = make_cudaExtent(w, h, layers), p.kind = cudaMemcpyHostToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = mode;
  t.filterMode = cudaFilterModeLinear;
  t.readMode = f.mode, t.normalizedCoords = normalized, t.seamlessCubemap = seamless;
  t.borderColor[0] = 0.5f, t.borderColor[1] = -2.0f, t.borderColor[2] = 7.0f, t.borderColor[3] = 1.0f;
  if (f.kind != F32) t.filterMode = cudaFilterModePoint; // a linear filter is for floats
  cudaTextureObject_t object = 0;
  ok(cudaCreateTextureObject(&object, &r, &t, nullptr), "cudaCreateTextureObject");
  const int n = int(reads.size());
  Read* at = nullptr;
  uint4* out = nullptr;
  ok(cudaMalloc((void**)&at, n * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, n * sizeof(uint4)), "cudaMalloc");
  ok(cudaMemcpy(at, reads.data(), n * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
  std::vector<uint4> got(n);
  for (int c = 0; c < 4; c++) {
    if (shape == 0) LAUNCH(gather<0>, n)(object, at, out, n, f.kind, c);
    else if (shape == 1) LAUNCH(gather<1>, n)(object, at, out, n, f.kind, c);
    else LAUNCH(gather<2>, n)(object, at, out, n, f.kind, c);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    ok(cudaMemcpy(got.data(), out, n * sizeof(uint4), cudaMemcpyDeviceToHost), "cudaMemcpy");
    for (int i = 0; i < n; i++)
      printf("%d %s/%s/%c/%d %08x %08x %08x %08x\n", line++, what, f.name, "rgba"[c], i, got[i].x, got[i].y, got[i].z, got[i].w);
  }
  ok(cudaFree(at), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  ok(cudaFreeArray(a), "cudaFreeArray");
}
int main() {
  const Format formats[] = {{"float4", cudaCreateChannelDesc<float4>(), 16, cudaReadModeElementType, F32},
                            {"uchar4", cudaCreateChannelDesc<uchar4>(), 4, cudaReadModeNormalizedFloat, F32},
                            {"uint4", cudaCreateChannelDesc<uint4>(), 16, cudaReadModeElementType, U32},
                            {"short4", cudaCreateChannelDesc<short4>(), 8, cudaReadModeElementType, S32}};
  // layered 2D, 5 by 5 texels and 3 layers
  std::vector<Read> flat, unit;
  const float xs[] = {-1.3f, -0.5f, 0.0f, 0.5f, 0.75f, 1.5f, 2.49f, 4.5f, 5.2f, 6.0f};
  const int layers[] = {0, 1, 2, -1, 3, 7};
  for (int l : layers)
    for (int j = 0; j < 10; j += 3)
      for (float x : xs) flat.push_back({x, xs[j], 0.0f, l}), unit.push_back({x / 5.0f, xs[j] / 5.0f, 0.0f, l});
  const cudaTextureAddressMode modes[] = {cudaAddressModeClamp, cudaAddressModeWrap, cudaAddressModeMirror, cudaAddressModeBorder};
  const char* mode_names[] = {"clamp", "wrap", "mirror", "border"};
  for (const Format& f : formats)
    for (int m = 0; m < 4; m++)
      for (int norm = 0; norm < 2; norm++) {
        if (!norm && (m == 1 || m == 2)) continue; // wrap and mirror need normalized coordinates
        char what[64];
        snprintf(what, sizeof what, "a2d/%s/%s", mode_names[m], norm ? "normalized" : "texels");
        run(0, what, f, 5, 3, cudaArrayLayered, modes[m], norm, false, norm ? unit : flat);
      }
  // cubemaps, 4 by 4 texels a face: directions over each face, its edges and its corners
  std::vector<Read> directions;
  const float st[] = {-1.0f, -0.9f, -0.5f, -0.1f, 0.3f, 0.75f, 0.95f, 1.0f};
  for (int face = 0; face < 6; face++)
    for (float s : st)
      for (float t : st) {
        float d[3];
        const int axis = face / 2;
        d[axis] = face % 2 ? -1.0f : 1.0f, d[(axis + 1) % 3] = s, d[(axis + 2) % 3] = t;
        directions.push_back({d[0], d[1], d[2], 0});
      }
  std::vector<Read> layered = directions;
  for (Read& r : layered) r.layer = int((&r - layered.data()) % 3) - (&r - layered.data()) % 7 / 6; // 0, 1, 2 and some -1
  for (const Format& f : formats)
    for (int seamless = 0; seamless < 2; seamless++) {
      run(1, seamless ? "cube/seamless" : "cube/plain", f, 4, 6, cudaArrayCubemap, cudaAddressModeClamp, true, seamless, directions);
      run(2, seamless ? "acube/seamless" : "acube/plain", f, 4, 12, cudaArrayCubemap | cudaArrayLayered, cudaAddressModeClamp, true, seamless, layered);
    }
  printf("%d end\n", line++);
  return 0;
}
