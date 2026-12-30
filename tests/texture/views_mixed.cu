// Resource views together with what came after them: textures with a side over 16,384, and gradient reads with several samples. Every texture here is read
// through a view, with another format of the same size, and some of the levels and layers. This makes views_mixed.txt on a GB10, a digest of 512 reads a line.
//   views_mixed [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#ifndef VIEW_SEED
#define VIEW_SEED 51017u
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

constexpr int kReads = 512, kLongLines = 300, kLines = 1000; // the first lines have a long side
static unsigned state = VIEW_SEED;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
/* From -1 to 1 in 1/2^20, times 2^e: no product or sum here is rounded. */
static float number(int e) { return ldexpf((float)((int)draw(2097153) - 1048576), e - 20); }
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
enum { UNSIGNED, SIGNED, FLOAT }; // as cudaChannelFormatKind has them, but the last
/* The formats of an array, and those of a view with four channels. */
struct Format {
  int channels, bits, kind;
};
constexpr Format kFormats[] = {{4, 8, UNSIGNED},  {4, 8, SIGNED},  {2, 16, UNSIGNED}, {2, 16, SIGNED},  {1, 32, UNSIGNED}, {2, 16, FLOAT}, {1, 32, FLOAT},  // of 4 bytes
                               {4, 16, UNSIGNED}, {4, 16, SIGNED}, {2, 32, UNSIGNED}, {4, 16, FLOAT},   {2, 32, FLOAT},                                     // of 8
                               {4, 32, UNSIGNED}, {4, 32, FLOAT}};                                                                                        // of 16
constexpr int kArrays[3][2] = {{0, 7}, {7, 5}, {12, 2}}; // the first of a size, and how many
struct View {
  const char* name;
  cudaResourceViewFormat format;
  int size; // 0 for 4 bytes, 1 for 8, 2 for 16
  bool bytes, whole;
};
constexpr View kViews[] = {{"u8", cudaResViewFormatUnsignedChar4, 0, true, true},    {"s8", cudaResViewFormatSignedChar4, 0, true, true},
                           {"u16", cudaResViewFormatUnsignedShort4, 1, false, true}, {"s16", cudaResViewFormatSignedShort4, 1, false, true},
                           {"f16", cudaResViewFormatHalf4, 1, false, false},         {"f32", cudaResViewFormatFloat4, 2, false, false}};
enum Shape { LINE, LINES, PLANE, PLANES, VOLUME, CUBE, CUBES };
constexpr const char* kShapes[] = {"line", "lines", "plane", "planes", "volume", "cube", "cubes"};
struct Read {
  float at[3], dx[3], dy[3];
  int layer;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int shape, int way, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float x = q.at[0], y = q.at[1], z = q.at[2], level = q.dx[0];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  const float4 wide = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), high = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  // way 0: no level, 1: a level, 2: derivatives
  switch (shape) {
    case LINE: out[i] = way == 0 ? tex1D<float4>(t, x) : way == 1 ? tex1DLod<float4>(t, x, level) : tex1DGrad<float4>(t, x, q.dx[0], q.dy[0]); break;
    case LINES: out[i] = way == 0 ? tex1DLayered<float4>(t, x, q.layer) : way == 1 ? tex1DLayeredLod<float4>(t, x, q.layer, level) : tex1DLayeredGrad<float4>(t, x, q.layer, q.dx[0], q.dy[0]); break;
    case PLANE: out[i] = way == 0 ? tex2D<float4>(t, x, y) : way == 1 ? tex2DLod<float4>(t, x, y, level) : tex2DGrad<float4>(t, x, y, dx, dy); break;
    case PLANES: out[i] = way == 0 ? tex2DLayered<float4>(t, x, y, q.layer) : way == 1 ? tex2DLayeredLod<float4>(t, x, y, q.layer, level) : tex2DLayeredGrad<float4>(t, x, y, q.layer, dx, dy); break;
    case VOLUME: out[i] = way == 0 ? tex3D<float4>(t, x, y, z) : way == 1 ? tex3DLod<float4>(t, x, y, z, level) : tex3DGrad<float4>(t, x, y, z, wide, high); break;
    case CUBE: out[i] = way == 0 ? texCubemap<float4>(t, x, y, z) : way == 1 ? texCubemapLod<float4>(t, x, y, z, level) : texCubemapGrad<float4>(t, x, y, z, wide, high); break;
    default: out[i] = way == 0 ? texCubemapLayered<float4>(t, x, y, z, q.layer) : way == 1 ? texCubemapLayeredLod<float4>(t, x, y, z, q.layer, level) : texCubemapLayeredGrad<float4>(t, x, y, z, q.layer, wide, high);
  }
}
static std::vector<Read> reads(int way, bool cube, int longest, bool normalized) {
  std::vector<Read> all(kReads);
  int scale = 0;
  while (longest >> scale > 1) scale++;
  for (Read& r : all) {
    for (int k = 0; k < 3; k++) {
      r.at[k] = number(0);
      const unsigned kind = draw(8);
      if (!cube) r.at[k] = kind ? fabsf(r.at[k]) : 3 * r.at[k]; // some are outside
      if (!normalized) r.at[k] = r.at[k] * longest;
    }
    const int size = -(int)draw(scale + 2), thin = size - (int)draw(5);
    for (int k = 0; k < 3; k++) {
      r.dx[k] = number(size);
      r.dy[k] = number(thin);
    }
    if (cube) {
      const int face = (int)draw(3);
      r.at[face] = draw(2) ? 1.0f : -1.0f;
      r.dx[face] = r.dy[face] = 0;
    }
    if (way == 1) r.dx[0] = 6 + 8 * number(0);
    r.layer = (int)draw(8) - 1;
  }
  return all;
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  const unsigned limits[] = {0, 1, 2, 3, 4, 6, 8, 11, 16, 1000};
  const int lengths[] = {16385, 20011, 32767, 32768, 50021, 65537, 100003, 131071}, sides[] = {1, 3, 16, 21, 64, 117, 128};
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  for (int line = 0; line < kLines; line++) {
    const bool longer = line < kLongLines;
    const View& v = kViews[draw(6)];
    const Format& f = kFormats[kArrays[v.size][0] + draw(kArrays[v.size][1])];
    const int shape = longer ? (int)draw(5) : 2 + (int)draw(5), way = longer ? (int)draw(3) : 2;
    const bool flat = shape == LINE || shape == LINES, layered = shape == LINES || shape == PLANES || shape == CUBES, cube = shape == CUBE || shape == CUBES;
    const bool mipmap = draw(3) != 0, plain = !mipmap && (shape == LINE || shape == PLANE);
    int w = sides[draw(7)], h = sides[draw(7)], d = 0;
    if (cube) h = w;
    if (longer) {
      const int n = lengths[draw(plain ? (shape == PLANE ? 7 : 8) : 4)], other = 1 + (int)draw(4);
      const bool turned = shape == PLANE && n <= 65536 && draw(2);
      w = shape == VOLUME || turned ? other : n, h = turned ? n : other;
      if (shape == VOLUME) d = n;
    } else if (shape == VOLUME) d = sides[draw(5)];
    if (layered) d = cube ? 24 : 5;
    if (shape == CUBE) d = 6;
    if (flat) h = 0;
    const int longest = std::max(std::max(w, h), shape == VOLUME ? d : 0);
    int most = 1;
    while (longest >> most) most++;
    const int levels = mipmap ? 1 + (int)draw((unsigned)most) : 1;
    const cudaExtent size = make_cudaExtent(w, h, d);
    const unsigned flags = (layered ? cudaArrayLayered : 0) | (cube ? cudaArrayCubemap : 0);
    const auto bits = [&](int c) { return c < f.channels ? f.bits : 0; };
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(bits(0), bits(1), bits(2), bits(3), f.kind == FLOAT ? cudaChannelFormatKindFloat : f.kind == SIGNED ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    of.resType = mipmap ? cudaResourceTypeMipmappedArray : cudaResourceTypeArray;
    if (mipmap) ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &c, size, levels, flags), "cudaMallocMipmappedArray");
    else ok(cudaMalloc3DArray(&of.res.array.array, &c, size, flags), "cudaMalloc3DArray");
    for (int l = 0; l < levels; l++) {
      const auto side = [&](int n) { return (size_t)std::max(n >> l, 1); };
      const size_t lw = side(w), lh = side(h), ld = layered || cube ? d : side(d), texel = f.channels * f.bits / 8;
      std::vector<unsigned char> texels(lw * lh * ld * texel);
      for (unsigned char& byte : texels) byte = (unsigned char)draw(256);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = of.res.array.array;
      if (mipmap) ok(cudaGetMipmappedArrayLevel(&p.dstArray, of.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), lw * texel, lw, lh), p.extent = make_cudaExtent(lw, lh, ld), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    cudaResourceViewDesc view;
    memset(&view, 0, sizeof view);
    view.format = v.format, view.width = w, view.height = h, view.depth = d;
    view.firstMipmapLevel = draw((unsigned)levels);
    view.lastMipmapLevel = view.firstMipmapLevel + draw((unsigned)levels - view.firstMipmapLevel);
    if (shape == CUBES) { // the first is a face, the others are cubes
      const unsigned first = draw(4), count = 1 + draw(4 - first);
      view.firstLayer = 6 * first, view.lastLayer = view.firstLayer + count - 1;
    } else if (layered) {
      view.firstLayer = draw(5);
      view.lastLayer = view.firstLayer + draw(5 - view.firstLayer);
    }
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    // Whole numbers that small stay whole for the element type: here all are read as fractions.
    t.readMode = f.kind == FLOAT || f.bits == 32 ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    const bool filter = !(f.kind != FLOAT && f.bits == 32); // CUDA refuses a filter for an array of 32-bit integers
    t.filterMode = filter && draw(3) ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = filter && draw(3) ? cudaFilterModeLinear : cudaFilterModePoint;
    t.normalizedCoords = mipmap || cube || way == 2 || draw(3) != 0;
    for (int i = 0; i < 3; i++) t.addressMode[i] = cube || !t.normalizedCoords ? cudaAddressModeClamp : (cudaTextureAddressMode)draw(4);
    t.maxAnisotropy = longer && shape != VOLUME && shape != LINES ? draw(2) : limits[draw(10)];
    t.maxMipmapLevelClamp = 99, t.seamlessCubemap = (int)draw(2), t.sRGB = v.bytes && v.format == cudaResViewFormatUnsignedChar4 && draw(2);
    if (shape == LINE && way == 2) t.maxAnisotropy = 1;
    cudaTextureObject_t object = 0;
    const cudaError_t made = cudaCreateTextureObject(&object, &of, &t, &view);
    const std::vector<Read> all = reads(way, cube, longest, t.normalizedCoords != 0);
    unsigned long long digest = 14695981039346656037ull;
    std::vector<unsigned> words(kReads * 4);
    if (made == cudaSuccess) {
      ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_all, kReads)(object, from, out, shape, way, kReads);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");
      for (const unsigned word : words)
        for (int i = 0; i < 4; i++) digest = (digest ^ (word >> 8 * i & 255)) * 1099511628211ull;
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
    if (line == only)
      for (int i = 0; i < kReads; i++) printf("%08x %08x %08x %08x\n", words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    printf("%d %s/%dx%dx%d/%s/%dx%d%c-%s%s/levels%u-%uof%d/layers%u-%u/%s-%s/%s/aniso%u/%c%c%c%s/way%d ", line, kShapes[shape], w, h, d, mipmap ? "mipmap" : "array", f.channels, f.bits, "usf"[f.kind], v.name, t.sRGB ? "srgb" : "",
           view.firstMipmapLevel, view.lastMipmapLevel, levels, view.firstLayer, view.lastLayer, t.filterMode ? "linear" : "point", t.mipmapFilterMode ? "linear" : "point", t.normalizedCoords ? "unit" : "texels", t.maxAnisotropy, "wcmb"[t.addressMode[0]], "wcmb"[t.addressMode[1]], "wcmb"[t.addressMode[2]], t.seamlessCubemap ? "-seamless" : "", way);
    if (made == cudaSuccess) printf("%016llx\n", digest);
    else printf("error-%d\n", (int)made);
    if (mipmap) ok(cudaFreeMipmappedArray(of.res.mipmap.mipmap), "cudaFreeMipmappedArray");
    else ok(cudaFreeArray(of.res.array.array), "cudaFreeArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
