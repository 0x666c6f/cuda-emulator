// Gradient reads with several samples and normalizedCoords = 0, where all that matters is mixed as in ../texture/aniso_mixed.cu: formats, shapes, resources, address modes, filters, limits, far and
// strange coordinates, and derivatives from nothing to the whole texture. An array with several levels has shares of a side all the same, all others texels. A line for each texture: the digest
// of 512 reads, and that of the same places with normalizedCoords = 1. One in eight takes one sample.   texels [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifndef ANISO_SEED
#define ANISO_SEED 81900u
#endif
#include "../texture/aniso_blend.h"
#ifndef NORMALIZED
#define NORMALIZED(n) n // replay.cpp puts others in their place
#define LIMIT_OF(limit) limit
#endif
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

static float near_edge() {
  const float edge = (float)draw(2);
  return edge + number(-4);
}

struct Read {
  float at[2], dx[2], dy[2];
  int layer;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int layered, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float2 dx = make_float2(q.dx[0], q.dx[1]), dy = make_float2(q.dy[0], q.dy[1]);
  out[i] = layered ? tex2DLayeredGrad<float4>(t, q.at[0], q.at[1], q.layer, dx, dy) : tex2DGrad<float4>(t, q.at[0], q.at[1], dx, dy);
}
static std::vector<Read> reads() {
  std::vector<Read> all(kReads);
  const float strange[] = {NAN, INFINITY, -INFINITY, 1e-40f, 0x1p-126f, -0.0f, 1e30f, 16.5f};
  for (int i = 0; i < kReads; i++) {
    Read& r = all[i];
    for (int a = 0; a < 2; a++) {
      const unsigned kind = draw(16);
      r.at[a] = kind < 7 ? fabsf(number(0)) : kind < 12 ? near_edge() : kind < 14 ? number(2) : kind == 14 ? number(6) : (float)(int)draw(9) / 4 - 1;
      if (draw(64) == 0) r.at[a] = strange[draw(8)];
    }
    const int size = -(int)draw(9), thin = size - (int)draw(6), kind = (int)draw(16);
    for (int a = 0; a < 2; a++) r.dx[a] = number(size), r.dy[a] = number(thin);
    if (kind < 3) r.dx[kind & 1] = r.dy[1 - (kind & 1)] = 0;                      // along the axes
    if (kind == 3) r.dy[0] = r.dy[1] = 0;                                          // no width
    if (kind == 4) r.dy[0] = -r.dx[0], r.dy[1] = -r.dx[1];                          // opposite
    if (kind == 5) r.dy[0] = r.dx[0] / 2, r.dy[1] = r.dx[1] / 2;                    // side by side
    if (kind == 6) r.dy[0] = -r.dx[1], r.dy[1] = r.dx[0];                           // a square
    if (kind == 7) r.dx[0] = ldexpf(r.dx[0], (int)draw(60)), r.dy[1] = ldexpf(r.dy[1], (int)draw(60)); // far over the texture
    if (kind == 8) r.dx[0] = ldexpf(r.dx[0], -(int)draw(60)), r.dy[1] = 0;           // nearly nothing
    if (kind == 9) r.dx[0] = r.dx[1] = r.dy[0] = r.dy[1] = 0;
    if (kind & 1)
      for (int a = 0; a < 2; a++) {
        const float dx = r.dx[a];
        r.dx[a] = r.dy[a], r.dy[a] = dx;
      }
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
static int capture(int only) {
  const int sides[][2] = {{320, 160}, {117, 43}, {64, 64}, {16, 8}, {5, 3}, {1, 1}, {1, 200}, {700, 2}, {257, 255}, {8192, 3}, {3, 4099}, {1023, 1}};
  const unsigned limits[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 1000, 0x80000000u, 0xFFFFFFFFu};
  const char* const modes[] = {"wrap", "clamp", "mirror", "border"};
  const char* const resources[] = {"array", "mipmap", "pitch"};
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  state = ANISO_SEED;
  for (int line = 0; line < kLines; line++) {
    const int format = line % FORMATS, *const side = sides[draw(12)], x_mode = (int)draw(4), y_mode = (int)draw(4), resource = (int)draw(8), kind = resource < 5 ? 1 : resource < 7 ? 0 : 2;
    const bool layered = kind != 2 && draw(3) == 0;
    const int depth = layered ? 3 : 0, linear = (int)draw(2), between = (int)draw(3) != 0, plain = (int)draw(4) == 0;
    int most = 1;
    while (side[0] >> most || side[1] >> most) most++;
    const int levels = kind == 1 && draw(2) ? 1 + (int)draw(most) : 1;
    const unsigned limit = draw(8) ? limits[draw(18)] : 1;
    const int width = bits_of(format), size = width / 8;
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(width, width, width, width, is_float(format) ? cudaChannelFormatKindFloat : format == SNORM8 || format == SNORM16 ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
    cudaResourceDesc of;
    memset(&of, 0, sizeof of);
    cudaArray_t array = 0;
    cudaMipmappedArray_t mipmap = 0;
    void* memory = 0;
    if (kind == 0) ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(side[0], side[1], depth), layered ? cudaArrayLayered : 0), "cudaMalloc3DArray");
    if (kind == 1) ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(side[0], side[1], depth), levels, layered ? cudaArrayLayered : 0), "cudaMallocMipmappedArray");
    for (int l = 0; l < levels; l++) {
      const size_t w = side[0] >> l ? side[0] >> l : 1, h = side[1] >> l ? side[1] >> l : 1, d = layered ? depth : 1, pitch = kind == 2 ? (w * 4 * size + 255) / 256 * 256 : w * 4 * size;
      std::vector<unsigned char> texels(pitch * h * d);
      for (size_t i = 0; i < w * h * d * 4; i++) {
        const size_t p = i / 4;
        const unsigned v = raw_texel(format, l, (int)(p % w), (int)(p / w % h), (int)(p / w / h), (int)(i % 4));
        memcpy(&texels[p / w * pitch + i % (4 * w) * size], &v, size);
      }
      if (kind == 2) {
        ok(cudaMalloc(&memory, texels.size()), "cudaMalloc");
        ok(cudaMemcpy(memory, texels.data(), texels.size(), cudaMemcpyHostToDevice), "cudaMemcpy");
        of.resType = cudaResourceTypePitch2D;
        of.res.pitch2D.devPtr = memory, of.res.pitch2D.desc = c, of.res.pitch2D.width = w, of.res.pitch2D.height = h, of.res.pitch2D.pitchInBytes = pitch;
        continue;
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
    t.addressMode[0] = (cudaTextureAddressMode)x_mode, t.addressMode[1] = (cudaTextureAddressMode)y_mode;
    for (int i = 0; i < 4; i++) t.borderColor[i] = number(1);
    t.maxAnisotropy = LIMIT_OF(limit), t.maxMipmapLevelClamp = (float)(levels - 1), t.sRGB = is_srgb(format), t.disableTrilinearOptimization = plain;
    t.readMode = is_float(format) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    t.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = between ? cudaFilterModeLinear : cudaFilterModePoint;
    const std::vector<Read> shares = reads();
    std::vector<Read> texels = shares; // the same places and derivatives, each product rounded once
    for (Read& r : texels)
      for (int a = 0; a < 2; a++)
        for (float* v : {&r.at[a], &r.dx[a], &r.dy[a]}) *v *= (float)(levels > 1 ? 1 : side[a]);
    printf("%d %s/%s%s/%dx%d/%d/%s-%s/%s/%s%s/%u", line, kFormats[format], resources[kind], layered ? "_layered" : "", side[0], side[1], levels, modes[x_mode], modes[y_mode], linear ? "linear" : "point",
           between ? "linear" : "point", plain ? "_plain" : "", limit);
    for (int normalized = 0; normalized < 2; normalized++) {
      t.normalizedCoords = NORMALIZED(normalized);
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
      ok(cudaMemcpy(from, (normalized ? shares : texels).data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_all, kReads)(object, from, out, layered, kReads);
      ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
      std::vector<float> values(kReads * 4);
      ok(cudaMemcpy(values.data(), out, values.size() * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy");
      printf(" %016llx", digest(values));
      if (line == only)
        for (size_t i = 0; i < values.size(); i++) {
          unsigned u;
          memcpy(&u, &values[i], 4);
          if (i % 4 == 0) printf("\n%a %a %a %a %a %a", texels[i / 4].at[0], texels[i / 4].at[1], texels[i / 4].dx[0], texels[i / 4].dx[1], texels[i / 4].dy[0], texels[i / 4].dy[1]);
          printf(" %08x", u);
        }
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
    printf("\n");
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    if (memory) ok(cudaFree(memory), "cudaFree");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return capture(argc > 1 ? atoi(argv[1]) : -1); }
#endif
