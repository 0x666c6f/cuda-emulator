// Reads of textures with a side over 16,384 that long_sides.cu does not have: with a linear filter, by tex2Dgather, of later levels, with derivatives,
// from arrays that surfaces may use too, and of cubemaps. This makes long_filter.txt on a GB10, a digest of 1,024 reads a line.
//   long_filter [LINE]: the numbers of that line too.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "long_sides.h"
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
using long_sides::Way;
using long_sides::kReads;
enum Call { LINE, LINE_LOD, LINES, PLANE, PLANE_LOD, PLANES, VOLUME, VOLUME_LOD, GATHER, LINE_GRAD, PLANE_GRAD, PLANES_GRAD, VOLUME_GRAD };
struct Shape {
  const char* name;
  int axis, resource; // of long_sides
  unsigned flags;
  Call call;
  int most, levels, lod;
  bool point; // without a filter too
};
constexpr Shape kShapes[] = {
    {"1d", 0, 0, 0, LINE, 131072, 1, 0, false},           {"1dsurface", 0, 0, 2, LINE, 32768, 1, 0, true},         {"1dlayered", 0, 0, 1, LINES, 32768, 1, 0, false},
    {"1dmipmap", 0, 1, 0, LINE_LOD, 32768, 2, 0, false},  {"1dmipmap1", 0, 1, 0, LINE_LOD, 32768, 1, 0, true},     {"1dlevel1", 0, 1, 0, LINE_LOD, 32768, 2, 1, true},
    {"2dx", 0, 0, 0, PLANE, 131072, 1, 0, false},         {"2dy", 1, 0, 0, PLANE, 65536, 1, 0, false},             {"2dsurfacex", 0, 0, 2, PLANE, 131072, 1, 0, true},
    {"2dsurfacey", 1, 0, 2, PLANE, 65536, 1, 0, true},    {"2dflagx", 0, 0, 8, PLANE, 32768, 1, 0, false},         {"2dflagy", 1, 0, 8, PLANE, 32768, 1, 0, false},
    {"2dlayeredx", 0, 0, 1, PLANES, 32768, 1, 0, false},  {"2dlayeredy", 1, 0, 1, PLANES, 32768, 1, 0, false},     {"2dmipmapx", 0, 1, 0, PLANE_LOD, 32768, 2, 0, false},
    {"2dmipmapy", 1, 1, 0, PLANE_LOD, 32768, 2, 0, false},{"2dmipmap1x", 0, 1, 0, PLANE_LOD, 32768, 1, 0, true},   {"2dpitchx", 0, 2, 0, PLANE, 131072, 1, 0, false},
    {"2dpitchy", 1, 2, 0, PLANE, 65000, 1, 0, false},     {"3dx", 0, 0, 0, VOLUME, 16384, 1, 0, false},            {"3dz", 2, 0, 0, VOLUME, 32768, 1, 0, false},
    {"3dlevel1z", 2, 1, 0, VOLUME_LOD, 32768, 5, 1, false},
    {"3dlevel2z", 2, 1, 0, VOLUME_LOD, 32768, 5, 2, true}, {"3dlevel3z", 2, 1, 0, VOLUME_LOD, 32768, 5, 3, true}, {"3dlevel4z", 2, 1, 0, VOLUME_LOD, 32768, 5, 4, false},
    {"3dlevel1y", 1, 1, 0, VOLUME_LOD, 16384, 5, 1, false}, {"gatherx", 0, 0, 8, GATHER, 32768, 1, 0, false},     {"gathery", 1, 0, 8, GATHER, 32768, 1, 0, false},        {"gatherplainx", 0, 0, 0, GATHER, 131072, 1, 0, false},
    {"1dgrad", 0, 1, 0, LINE_GRAD, 32768, 99, 0, true},   {"2dgradx", 0, 1, 0, PLANE_GRAD, 32768, 99, 0, true},    {"2dgrady", 1, 1, 0, PLANE_GRAD, 32768, 99, 0, true},
    {"2dlayeredgradx", 0, 1, 1, PLANES_GRAD, 32768, 99, 0, true}, {"3dgradz", 2, 1, 0, VOLUME_GRAD, 32768, 99, 0, true}};
struct Read {
  float at, along, across; // the place on the long side, and two derivatives
  int a, b;
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float4* out, int call, int axis, bool normalized, int lod, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  const float a = normalized ? (r.a + 0.5f) / 2 : r.a + 0.5f, b = normalized ? (r.b + 0.5f) / 2 : r.b + 0.5f;
  const float x = axis == 0 ? r.at : a, y = axis == 1 ? r.at : axis == 0 ? a : b, z = axis == 2 ? r.at : b, no = 0;
  const float2 d = axis == 0 ? make_float2(r.along, 0) : make_float2(0, r.along), e = axis == 0 ? make_float2(0, r.across) : make_float2(r.across, 0);
  float4 v = make_float4(0, 0, 0, 0);
  switch (call) {
    case LINE: v.x = tex1D<float>(t, r.at); break;
    case LINE_LOD: v.x = tex1DLod<float>(t, r.at, lod); break;
    case LINES: v.x = tex1DLayered<float>(t, r.at, r.b); break;
    case PLANE: v.x = tex2D<float>(t, x, y); break;
    case PLANE_LOD: v.x = tex2DLod<float>(t, x, y, lod); break;
    case PLANES: v.x = tex2DLayered<float>(t, x, y, r.b); break;
    case VOLUME: v.x = tex3D<float>(t, x, y, z); break;
    case VOLUME_LOD: v.x = tex3DLod<float>(t, x, y, z, lod); break;
    case GATHER: v = tex2Dgather<float4>(t, x, y, 0); break;
    case LINE_GRAD: v.x = tex1DGrad<float>(t, r.at, r.along, r.across); break;
    case PLANE_GRAD: v.x = tex2DGrad<float>(t, x, y, d, e); break;
    case PLANES_GRAD: v.x = tex2DLayeredGrad<float>(t, x, y, r.b, d, e); break;
    default: v.x = tex3DGrad<float>(t, x, y, z, make_float4(no, no, r.along, no), make_float4(r.across, no, no, no));
  }
  out[i] = v;
}
/* Sides of all lengths together: how finely a coordinate is cut goes by all sides. `kind`: 0 a mipmap, 1 an array, 2 one for gather,
 * 3 layers. Only the texels that are read are written: a line along each axis, with the other coordinates at 0. */
struct Mixed {
  int side[3], kind;
};
constexpr Mixed kMixed[] = {
    {{3001, 8191, 0}, 0},     {{3001, 8193, 0}, 0},     {{8193, 3001, 0}, 0},     {{3001, 16383, 0}, 0},    {{3001, 16385, 0}, 0},    {{16385, 3001, 0}, 0},    {{3001, 32767, 0}, 0},
    {{20011, 1001, 0}, 0},    {{3001, 8191, 0}, 1},     {{3001, 10007, 0}, 1},    {{3001, 20011, 0}, 1},    {{3001, 65535, 0}, 1},    {{65535, 3001, 0}, 1},    {{65537, 3001, 0}, 1},
    {{100003, 1001, 0}, 1},   {{3001, 10007, 0}, 2},    {{20011, 3001, 0}, 2},    {{3001, 20011, 2}, 3},    {{10007, 3001, 2}, 3},    {{3001, 1001, 30}, 0},    {{1001, 51, 2300}, 0},
    {{1001, 51, 2301}, 0},   {{51, 1001, 2300}, 1},   {{51, 1001, 2301}, 1},   {{30, 4001, 3000}, 0},    {{8191, 30, 1001}, 0},    {{8193, 30, 1001}, 0},    {{30, 8193, 1001}, 0},
    {{16383, 10, 1001}, 1},   {{8193, 8, 2300}, 0},     {{8193, 8, 2301}, 0},     {{8, 16383, 3001}, 1},   {{30, 1001, 10007}, 0},   {{1001, 30, 16383}, 0},   {{30, 1001, 16385}, 0},   {{1001, 10, 20011}, 1},   {{4, 1001, 32767}, 0}};
__global__ void read_mixed(cudaTextureObject_t t, const float* at, float4* out, int call, int axis, int lod, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = axis == 0 ? at[i] : 0, y = axis == 1 ? at[i] : 0, z = axis == 2 ? at[i] : 0;
  out[i] = make_float4(call == VOLUME_LOD ? tex3DLod<float>(t, x, y, z, lod) : call == VOLUME ? tex3D<float>(t, x, y, z) : call == PLANE_LOD ? tex2DLod<float>(t, x, y, lod) : call == PLANES ? tex2DLayered<float>(t, x, y, 1) : tex2D<float>(t, x, y), 0, 0, 0);
}
struct Direction {
  float at[3];
};
__global__ void read_cube(cudaTextureObject_t t, const Direction* reads, float4* out, bool layered, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* const p = reads[i].at;
  out[i] = make_float4(layered ? texCubemapLayered<float>(t, p[0], p[1], p[2], 0) : texCubemap<float>(t, p[0], p[1], p[2]), 0, 0, 0);
}
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static uint32_t state = LONG_SEED;
static uint32_t draw(uint32_t k) { return state = state * 1664525u + 1013904223u, (state >> 8) % k; }
/* Unlike everywhere, and unlike on each level. */
static uint32_t mixed(uint32_t l, uint32_t x, uint32_t y, uint32_t z) {
  uint32_t v = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ z * 0xC2B2AE3Du ^ (l + 1) * 0x27D4EB2Fu;
  return v ^= v >> 15, v *= 0x2C1B3C6Du, v ^ v >> 13;
}
static int only = -1, line = 0;
static void report(const char* name, int n, const char* way, const char* filter, const float4* out) {
  std::vector<uint32_t> values(kReads * 4);
  ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  ok(cudaMemcpy(values.data(), out, kReads * sizeof(float4), cudaMemcpyDeviceToHost), "cudaMemcpy");
  if (line == only)
    for (int i = 0; i < kReads; i++) printf("%08x %08x %08x %08x\n", values[4 * i], values[4 * i + 1], values[4 * i + 2], values[4 * i + 3]);
  printf("%d %s/%d/%s/%s %016llx\n", line++, name, n, way, filter, (unsigned long long)long_sides::digest(values));
}
static void sides(const Shape& s, int n, Read* from, float4* out) {
  const bool flat = s.call == LINE || s.call == LINE_LOD || s.call == LINES || s.call == LINE_GRAD, layered = s.flags & 1, volume = s.call == VOLUME || s.call == VOLUME_LOD || s.call == VOLUME_GRAD, grad = s.call >= LINE_GRAD;
  int e[3] = {2, flat ? 0 : 2, layered || volume ? 2 : 0};
  e[s.axis] = n;
  const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  cudaArray_t array = 0;
  cudaMipmappedArray_t mipmap = 0;
  void* memory = 0;
  size_t pitch = 0;
  int levels = 1;
  while (levels < s.levels && n >> levels) levels++;
  if (s.resource == long_sides::ARRAY) ok(cudaMalloc3DArray(&array, &c, make_cudaExtent(e[0], e[1], e[2]), s.flags), "cudaMalloc3DArray"), r.resType = cudaResourceTypeArray, r.res.array.array = array;
  if (s.resource == long_sides::MIPMAP) ok(cudaMallocMipmappedArray(&mipmap, &c, make_cudaExtent(e[0], e[1], e[2]), levels, s.flags), "cudaMallocMipmappedArray"), r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = mipmap;
  if (s.resource == long_sides::PITCH) ok(cudaMallocPitch(&memory, &pitch, 4 * e[0], e[1]), "cudaMallocPitch"), r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = c, r.res.pitch2D.width = e[0], r.res.pitch2D.height = e[1], r.res.pitch2D.pitchInBytes = pitch;
  for (int l = 0; l < levels; l++) {
    const auto side = [&](int v, bool halved) { return v ? halved && v >> l == 0 ? 1 : halved ? v >> l : v : 1; };
    const int w = side(e[0], true), h = side(e[1], true), d = side(e[2], volume);
    std::vector<float> texels((size_t)w * h * d);
    for (size_t i = 0; i < texels.size(); i++) texels[i] = (float)(mixed(l, (uint32_t)(i % w), (uint32_t)(i / w % h), (uint32_t)(i / w / h)) >> 12);
    cudaMemcpy3DParms m;
    memset(&m, 0, sizeof m);
    m.srcPtr = make_cudaPitchedPtr(texels.data(), (size_t)w * 4, w, h), m.extent = make_cudaExtent(w, h, d), m.kind = cudaMemcpyHostToDevice;
    if (memory) m.dstPtr = make_cudaPitchedPtr(memory, pitch, w, h), m.extent.width *= 4;
    m.dstArray = array;
    if (mipmap) ok(cudaGetMipmappedArrayLevel(&m.dstArray, mipmap, l), "cudaGetMipmappedArrayLevel");
    ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
  }
  for (const Way& way : long_sides::kWays)
    for (int linear = s.point ? 0 : 1; linear < 2; linear++) {
      if (mipmap && !way.normalized) continue;
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      for (int i = 0; i < 3; i++) t.addressMode[i] = i == s.axis ? (cudaTextureAddressMode)way.mode : cudaAddressModeClamp;
      t.normalizedCoords = way.normalized, t.readMode = cudaReadModeElementType, t.maxMipmapLevelClamp = 99, t.borderColor[0] = 3;
      t.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = grad && linear ? cudaFilterModeLinear : cudaFilterModePoint;
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
      std::vector<Read> all;
      for (const long_sides::Read& q : long_sides::reads(s.lod ? n >> s.lod : n, way)) {
        const float along = (float)(8 + draw(8)), across = (float)(8 + draw(8));
        const int small = (int)draw(20), smaller = (int)draw(20), sign = draw(2) ? 1 : -1;
        all.push_back({q.at, sign * ldexpf(along, -small - 2), ldexpf(across, -smaller - 2), q.a, q.b});
      }
      ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_all, kReads)(object, from, out, (int)s.call, s.axis, way.normalized, s.lod, kReads);
      report(s.name, n, way.name, linear ? "linear" : "point", out);
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
  if (array) ok(cudaFreeArray(array), "cudaFreeArray");
  if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
  if (memory) ok(cudaFree(memory), "cudaFree");
}
static void mixed_sides(const Mixed& s, float4* out) {
  const cudaChannelFormatDesc c = cudaCreateChannelDesc<float>();
  const cudaExtent extent = make_cudaExtent(s.side[0], s.side[1], s.side[2]);
  const bool volume = s.side[2] && s.kind != 3;
  const int call = s.kind == 0 ? (volume ? VOLUME_LOD : PLANE_LOD) : volume ? VOLUME : s.kind == 3 ? PLANES : PLANE, levels = s.kind ? 1 : 3;
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = s.kind ? cudaResourceTypeArray : cudaResourceTypeMipmappedArray;
  if (s.kind) ok(cudaMalloc3DArray(&r.res.array.array, &c, extent, s.kind == 2 ? cudaArrayTextureGather : s.kind == 3 ? cudaArrayLayered : 0), "cudaMalloc3DArray");
  else ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, extent, levels, 0), "cudaMallocMipmappedArray");
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
  t.normalizedCoords = 1, t.filterMode = cudaFilterModeLinear, t.maxMipmapLevelClamp = 99;
  cudaTextureObject_t object = 0;
  ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
  float* from = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(float)), "cudaMalloc");
  for (int l = 0; l < levels; l++) {
    int side[3];
    for (int k = 0; k < 3; k++) side[k] = k == 2 && s.kind == 3 ? 2 : s.side[k] >> l ? s.side[k] >> l : 1;
    for (int axis = 0; axis < 3; axis++) {
      int q[3];
      for (int k = 0; k < 3; k++) q[k] = k == axis || side[k] < 2 ? side[k] : 2;
      std::vector<float> texels((size_t)q[0] * q[1] * q[2]);
      for (size_t i = 0; i < texels.size(); i++) texels[i] = (float)(mixed(l, (uint32_t)(i % q[0]), (uint32_t)(i / q[0] % q[1]), (uint32_t)(i / q[0] / q[1])) >> 12);
      cudaMemcpy3DParms m;
      memset(&m, 0, sizeof m);
      m.srcPtr = make_cudaPitchedPtr(texels.data(), (size_t)q[0] * 4, q[0], q[1]), m.extent = make_cudaExtent(q[0], q[1], q[2]), m.kind = cudaMemcpyHostToDevice;
      if (s.kind) m.dstArray = r.res.array.array;
      else ok(cudaGetMipmappedArrayLevel(&m.dstArray, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
      ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
    }
    for (int axis = 0; axis < (volume ? 3 : 2); axis++) {
      std::vector<float> at(kReads);
      for (float& v : at) v = (float)draw(1u << 24) / (1u << 24);
      ok(cudaMemcpy(from, at.data(), kReads * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy");
      LAUNCH(read_mixed, kReads)(object, from, out, call, axis, l, kReads);
      char name[64];
      const char* const kinds[] = {"mipmap", "array", "gather", "layered"};
      snprintf(name, sizeof name, "%s%dx%dx%d", kinds[s.kind], s.side[0], s.side[1], s.side[2]);
      report(name, side[axis], axis == 0 ? "x" : axis == 1 ? "y" : "z", "linear", out);
    }
  }
  ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  ok(cudaFree(from), "cudaFree");
  if (s.kind) ok(cudaFreeArray(r.res.array.array), "cudaFreeArray");
  else ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
}
/* A cubemap has two long sides and takes gigabytes. Only squares of 40 texels are written and read: at the ends, in the middle, and around 8,192. They lie the
 * same way from both ends, so that the next face has its own beside each. */
static void cubes(int n, bool layered, float4* out) {
  constexpr int kSquare = 40;
  std::set<int> begins;
  for (const int b : {0, 8170, n / 2 - 7}) begins.insert(b), begins.insert(n - kSquare - b);
  const std::vector<int> begin(begins.begin(), begins.end());
  const cudaChannelFormatDesc c = cudaCreateChannelDesc<unsigned char>();
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray;
  ok(cudaMalloc3DArray(&r.res.array.array, &c, make_cudaExtent(n, n, 6), cudaArrayCubemap | (layered ? cudaArrayLayered : 0)), "cudaMalloc3DArray");
  for (int face = 0; face < 6; face++)
    for (const int y : begin)
      for (const int x : begin) {
        unsigned char square[kSquare * kSquare];
        for (int i = 0; i < kSquare * kSquare; i++) square[i] = (unsigned char)mixed(0, x + i % kSquare, y + i / kSquare, face);
        cudaMemcpy3DParms m;
        memset(&m, 0, sizeof m);
        m.srcPtr = make_cudaPitchedPtr(square, kSquare, kSquare, kSquare), m.dstArray = r.res.array.array, m.dstPos = make_cudaPos(x, y, face);
        m.extent = make_cudaExtent(kSquare, kSquare, 1), m.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&m), "cudaMemcpy3D");
      }
  Direction* from = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Direction)), "cudaMalloc");
  for (int way = 0; way < 3; way++) {
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
    t.normalizedCoords = 1, t.readMode = cudaReadModeNormalizedFloat, t.filterMode = way ? cudaFilterModeLinear : cudaFilterModePoint, t.seamlessCubemap = way == 2;
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
    std::vector<Direction> all(kReads);
    for (Direction& q : all) {
      const int face = (int)draw(6);
      for (int k = 0; k < 3; k++) {
        if (k == face / 2) { q.at[k] = face & 1 ? -1.0f : 1.0f; continue; }
        // From the third texel of a square on, or from its edge if that is the edge of the face.
        const int b = begin[draw((uint32_t)begin.size())];
        const int first = b == 0 ? 0 : 2, last = b == n - kSquare ? kSquare : kSquare - 2, in = first + (int)draw((uint32_t)(last - first));
        const double part = draw(3) ? draw(257) / 256.0 : 0;
        q.at[k] = (float)(2 * (b + in + part) / n - 1);
        const int steps = part == 0 ? (int)draw(9) - 4 : 0;
        for (int i = steps; i; i += i < 0 ? 1 : -1) q.at[k] = nextafterf(q.at[k], i < 0 ? -2.0f : 2.0f);
        q.at[k] = fminf(fmaxf(q.at[k], -1.0f), 1.0f);
      }
    }
    ok(cudaMemcpy(from, all.data(), kReads * sizeof(Direction), cudaMemcpyHostToDevice), "cudaMemcpy");
    LAUNCH(read_cube, kReads)(object, from, out, layered, kReads);
    report(layered ? "cubelayered" : "cube", n, way == 2 ? "seamless" : "apart", way ? "linear" : "point", out);
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFreeArray(r.res.array.array), "cudaFreeArray");
}
int main(int argc, char** argv) {
  if (argc > 1) only = atoi(argv[1]);
  Read* from = 0;
  float4* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float4)), "cudaMalloc");
  for (const Shape& s : kShapes)
    for (const int n : std::set<int>{16383, 16385, 20011, 50021, 65537, 100003, s.most - 1, s.most})
      if (n <= s.most) sides(s, n, from, out);
  for (const Mixed& s : kMixed) mixed_sides(s, out);
  for (const int n : {16383, 16385, 20011}) cubes(n, false, out), cubes(n, true, out);
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
