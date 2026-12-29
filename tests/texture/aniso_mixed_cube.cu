// aniso_mixed.cu for cubemaps: formats, sides, arrays and mipmaps, layers, both filters, seamless or not, every kind of limit, strange directions, and
// derivatives from nothing to over the whole cube. This makes aniso_mixed_cube.txt on a GB10, a digest of 512 reads a line.   aniso_mixed_cube [LINE]
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifndef ANISO_SEED
#define ANISO_SEED 60607u
#endif
#include "aniso_blend.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

constexpr int kLines = 640, kReads = 512;
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
/* From -1 to 1 in 1/2^20, times 2^e: no product or sum here is rounded, so every compiler makes the same reads. */
static float number(int e) { return ldexpf((float)((int)draw(2097153) - 1048576), e - 20); }

/* Near one edge of a face or the other. */
static float near_edge() {
  const int side = draw(2) ? 1 : -1;
  return side * (1 - fabsf(number(-3)));
}

struct Read {
  float at[3], dx[3], dy[3];
  int layer;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int layered, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float4 dx = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  out[i] = layered ? texCubemapLayeredGrad<float4>(t, q.at[0], q.at[1], q.at[2], q.layer, dx, dy) : texCubemapGrad<float4>(t, q.at[0], q.at[1], q.at[2], dx, dy);
}
static std::vector<Read> reads() {
  std::vector<Read> all(kReads);
  const float strange[] = {NAN, INFINITY, -INFINITY, 1e-40f, 0x1p-126f, -0.0f, 1e30f, 0};
  for (int i = 0; i < kReads; i++) {
    Read& r = all[i];
    const int face = (int)draw(6), m = face / 2, a = (m + 1) % 3, b = (m + 2) % 3, kind = (int)draw(16), axes[2] = {a, b};
    r.at[m] = face & 1 ? -1.0f : 1.0f;
    for (const int k : axes) {
      const unsigned where = draw(8);
      r.at[k] = where < 3 ? number(0) : where < 6 ? near_edge() : where == 6 ? (float)((int)draw(33) - 16) / 16 : r.at[m];
    }
    const int size = 1 - (int)draw(9), thin = size - (int)draw(6);
    for (const int k : axes) r.dx[k] = number(size), r.dy[k] = number(thin);
    r.dx[m] = draw(3) ? 0 : number(size - 1), r.dy[m] = draw(3) ? 0 : number(thin - 1);
    if (kind == 0) r.dx[a] = r.dy[b] = 0;
    if (kind == 1) r.dy[0] = r.dy[1] = r.dy[2] = 0;
    if (kind == 2)
      for (int k = 0; k < 3; k++) r.dy[k] = -r.dx[k];
    if (kind == 3)
      for (int k = 0; k < 3; k++) r.dy[k] = r.dx[k] / 2;
    if (kind == 4) r.dx[a] = ldexpf(r.dx[a], (int)draw(60)), r.dy[b] = ldexpf(r.dy[b], (int)draw(60)); // far over the cube
    if (kind == 5) r.dx[a] = ldexpf(r.dx[a], -(int)draw(60)), r.dy[b] = 0;
    if (kind == 6)
      for (int k = 0; k < 3; k++) r.dx[k] = r.dy[k] = 0;
    const int scale = draw(4) ? 0 : (int)draw(41) - 20;
    for (int k = 0; k < 3; k++) {
      const float dx = ldexpf(r.dx[k], scale), dy = ldexpf(r.dy[k], scale);
      r.at[k] = ldexpf(r.at[k], scale), r.dx[k] = kind & 1 ? dy : dx, r.dy[k] = kind & 1 ? dx : dy;
    }
    if (draw(24) == 0) r.at[draw(3)] = strange[draw(8)];
    if (draw(200) == 0) r.at[0] = r.at[1] = r.at[2] = 0;
    r.layer = (int)draw(6) - 1;
  }
  return all;
}
static unsigned long long digest(const std::vector<float>& v) {
  unsigned long long h = 0xCBF29CE484222325ull;
  for (size_t i = 0; i < v.size(); i++) {
    unsigned w;
    memcpy(&w, &v[i], 4);
    for (int b = 0; b < 32; b += 8) h = (h ^ (w >> b & 255u)) * 0x100000001B3ull;
  }
  return h;
}
int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  const int sides[] = {1, 2, 3, 8, 21, 64, 100, 128, 255};
  const unsigned limits[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 1000, 0x80000000u, 0xFFFFFFFFu};
  const char* const resources[] = {"array", "mipmap"};
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  state = ANISO_SEED;
  for (int line = 0; line < kLines; line++) {
    const int format = line % FORMATS, side = sides[draw(9)], kind = draw(4) != 0;
    const bool layered = draw(3) == 0, seamless = draw(2) != 0;
    const int depth = layered ? 18 : 6, linear = (int)draw(2), between = (int)draw(3) != 0, plain = (int)draw(4) == 0;
    int most = 1;
    while (side >> most) most++;
    const int levels = kind == 1 ? 1 + (int)draw(most) : 1;
    const unsigned limit = limits[draw(18)];
    const int width = bits_of(format), size = width / 8;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(width, width, width, width, is_float(format) ? cudaChannelFormatKindFloat : format == SNORM8 || format == SNORM16 ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    const unsigned flags = cudaArrayCubemap | (layered ? cudaArrayLayered : 0);
    cudaArray_t array = 0;
    cudaMipmappedArray_t mipmap = 0;
    if (kind == 0) ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(side, side, depth), flags), "cudaMalloc3DArray");
    if (kind == 1) ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(side, side, depth), levels, flags), "cudaMallocMipmappedArray");
    for (int l = 0; l < levels; l++) {
      const size_t w = side >> l ? side >> l : 1, h = w, d = depth, pitch = w * 4 * size;
      std::vector<unsigned char> texels(pitch * h * d);
      for (size_t i = 0; i < w * h * d * 4; i++) {
        const size_t p = i / 4;
        const unsigned v = raw_texel(format, l, (int)(p % w), (int)(p / w % h), (int)(p / w / h), (int)(i % 4));
        memcpy(&texels[p / w * pitch + i % (4 * w) * size], &v, size);
      }
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.dstArray = array;
      if (kind == 1) ok(cudaGetMipmappedArrayLevel(&p.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
      p.srcPtr = make_cudaPitchedPtr(texels.data(), pitch, w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
    if (kind == 0) of.resType = cudaResourceTypeArray, of.res.array.array = array;
    if (kind == 1) of.resType = cudaResourceTypeMipmappedArray, of.res.mipmap.mipmap = mipmap;
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
    t.seamlessCubemap = seamless;
    t.normalizedCoords = 1, t.maxAnisotropy = limit, t.maxMipmapLevelClamp = (float)(levels - 1), t.sRGB = is_srgb(format), t.disableTrilinearOptimization = plain;
    t.readMode = is_float(format) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    t.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = between ? cudaFilterModeLinear : cudaFilterModePoint;
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
    const std::vector<Read> r = reads();
    ok(cudaMemcpy(from, r.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    LAUNCH(read_all, kReads)(object, from, out, layered, kReads);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<float> values(kReads * 4);
    ok(cudaMemcpy(values.data(), out, values.size() * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
    if (line == only)
      for (size_t i = 0; i < values.size(); i++) {
        unsigned u;
        memcpy(&u, &values[i], 4);
        printf("%08x%c", u, i % 4 == 3 ? '\n' : ' ');
      }
    printf("%d %s/%s%s/%d/%d/%s/%s/%s%s/%u %016llx\n", line, kFormats[format], resources[kind], layered ? "_layered" : "", side, levels, seamless ? "seamless" : "apart", linear ? "linear" : "point",
           between ? "linear" : "point", plain ? "_plain" : "", limit, digest(values));
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
