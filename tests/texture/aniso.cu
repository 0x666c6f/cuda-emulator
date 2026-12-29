// maxAnisotropy over 1: which values CUDA takes, and what is read with them. A value could be refused, cut to the largest one, or change
// nothing, so that every group of lines has the same reads with 24 values, and one line for each: its number, the group, the value and a
// digest, or the weights of the texels. On a GB10 this makes aniso.txt; check.py compares the emulator, and the values with each other.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "fetch.cuh"

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
static bool rejected(cudaTextureObject_t, int, const Query&) { return false; }
constexpr bool kEmulator = false;
#else
constexpr bool kEmulator = true; // emulator.cpp has `rejected`
#endif

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
const unsigned kValues[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 32, 1000, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};

struct Kind {
  const char* name;
  int op, w, h, d, levels, flags;
  bool normalized; // the coordinates, for one level. With more levels they always are.
};
constexpr int kCube = cudaArrayCubemap, kLayers = cudaArrayLayered;
const Kind kTaken[] = {{"1d", T1D, 16, 0, 0, 1, 0},          {"2d", T2D, 16, 8, 0, 1, 0},           {"3d", T3D, 16, 8, 4, 1, 0},
                       {"1dlayered", T1DL, 16, 0, 3, 1, kLayers}, {"2dlayered", T2DL, 16, 8, 3, 1, kLayers}, {"cube", CUBE, 8, 8, 6, 1, kCube},
                       {"cubelayered", CUBEL, 8, 8, 12, 1, kCube | kLayers}, {"1dmip", T1D, 16, 0, 0, 5, 0}, {"2dmip", T2D, 16, 8, 0, 5, 0},
                       {"3dmip", T3D, 16, 8, 4, 5, 0},       {"cubemip", CUBE, 8, 8, 6, 4, kCube},  {"linear", FETCH1D, 16, 0, 0, 1, 0},
                       {"pitch", T2D, 16, 8, 0, 1, 0}};
constexpr int kLinear = 11, kPitch = 12;
const Kind kLevels[] = {{"lod1d", L1D, 64, 0, 0, 7, 0},        {"lod2d", L2D, 64, 32, 0, 7, 0},        {"lod3d", L3D, 16, 16, 8, 5, 0},
                        {"lod1dlayered", L1DL, 64, 0, 3, 7, kLayers}, {"lod2dlayered", L2DL, 64, 32, 3, 7, kLayers}, {"lodcube", LCUBE, 32, 32, 6, 6, kCube},
                        {"lodcubelayered", LCUBEL, 16, 16, 12, 5, kCube | kLayers}, {"grad3d", G3D, 16, 16, 8, 5, 0}};
const Kind kGradients[] = {{"grad1d", G1D, 64, 0, 0, 7, 0}, {"grad2d", G2D, 64, 64, 0, 7, 0}, {"grad1dlayered", G1DL, 64, 0, 3, 7, kLayers},
                           {"grad2dlayered", G2DL, 64, 64, 3, 7, kLayers}, {"gradcube", GCUBE, 32, 32, 6, 6, kCube},
                           {"gradcubelayered", GCUBEL, 16, 16, 12, 5, kCube | kLayers}};
const Kind kFlat[] = {{"grad1dflat", G1D, 64, 0, 0, 1, 0, true}, {"grad2dflat", G2D, 64, 64, 0, 1, 0, true}, {"grad3dflat", G3D, 16, 16, 8, 1, 0, true},
                      {"grad1dlayeredflat", G1DL, 64, 0, 3, 1, kLayers, true}, {"grad2dlayeredflat", G2DL, 64, 64, 3, 1, kLayers, true},
                      {"gradcubeflat", GCUBE, 32, 32, 6, 1, kCube, true}, {"gradcubelayeredflat", GCUBEL, 16, 16, 12, 1, kCube | kLayers, true},
                      {"grad1dtexels", G1D, 64, 0, 0, 1, 0}, {"grad2dtexels", G2D, 64, 64, 0, 1, 0}, {"grad2dlayeredtexels", G2DL, 64, 64, 3, 1, kLayers},
                      {"grad1dlinear", G1D, 64, 0, 0, 1, 0}, {"grad2dpitch", G2D, 64, 64, 0, 1, 0, true}, {"grad2dpitchtexels", G2D, 64, 64, 0, 1, 0}};
constexpr int kFlatLinear = 10; // and pitched memory after it
static bool is_normalized(const Kind& k) { return k.normalized || k.levels > 1 || k.flags & kCube; }
static int side(int n, int l) { return n >> l ? n >> l : 1; }

static unsigned state = 1;
static unsigned draw() { return state = state * 1664525u + 1013904223u, state >> 8; } // 24 bits
static float part() { return (float)draw() / 16777216.0f; }                           // 0 to 1

struct Resource {
  Kind k;
  cudaResourceDesc desc;
  cudaArray_t array = 0;
  cudaMipmappedArray_t mipmap = 0;
  void* memory = 0;
  // column < 0: texels drawn at random. Otherwise column + c of channel c is 1, and the rest 0.
  Resource(const Kind& kind, int number, int column = -1) : k(kind) {
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
    memset(&desc, 0, sizeof desc);
    state = 12345;
    const auto fill = [&](size_t n, int w) {
      std::vector<float> t(4 * n);
      for (size_t i = 0; i < 4 * n; i++) t[i] = column < 0 ? (float)(draw() >> 12) : (float)((int)(i / 4 % w) == column + (int)(i % 4));
      return t;
    };
    if (number == kLinear || number == kPitch) {
      const int h = k.h ? k.h : 1;
      const std::vector<float> t = fill(k.w * h, k.w);
      const size_t bytes = t.size() * 4;
      ok(cudaMalloc((void**)&memory, bytes), "cudaMalloc");
      ok(cudaMemcpy(memory, t.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
      if (number == kLinear) {
        desc.resType = cudaResourceTypeLinear;
        desc.res.linear.devPtr = memory, desc.res.linear.desc = c, desc.res.linear.sizeInBytes = bytes;
      } else {
        desc.resType = cudaResourceTypePitch2D;
        desc.res.pitch2D.devPtr = memory, desc.res.pitch2D.desc = c, desc.res.pitch2D.width = k.w, desc.res.pitch2D.height = h;
        desc.res.pitch2D.pitchInBytes = k.w * 16;
      }
      return;
    }
    const cudaExtent size = make_cudaExtent(k.w, k.h, k.d);
    if (k.levels == 1) {
      ok(cudaMalloc3DArray(&array, &c, size, k.flags), "cudaMalloc3DArray");
      desc.resType = cudaResourceTypeArray, desc.res.array.array = array;
    } else {
      ok(cudaMallocMipmappedArray(&mipmap, &c, size, k.levels, k.flags), "cudaMallocMipmappedArray");
      desc.resType = cudaResourceTypeMipmappedArray, desc.res.mipmap.mipmap = mipmap;
    }
    for (int l = 0; l < k.levels; l++) {
      cudaArray_t to = array;
      if (mipmap) ok(cudaGetMipmappedArrayLevel(&to, mipmap, l), "cudaGetMipmappedArrayLevel");
      const size_t w = side(k.w, l), h = side(k.h, l), d = k.flags ? k.d : side(k.d, l);
      std::vector<float> t = fill(w * h * d, (int)w);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr(t.data(), w * 16, w, h);
      p.dstArray = to, p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
  }
  ~Resource() {
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    if (memory) ok(cudaFree(memory), "cudaFree");
  }
};
struct Mode {
  int filter, between, plain; // of the texels, of the levels, disableTrilinearOptimization
  float bias, low, high;
};
static cudaTextureDesc description(const Kind& k, const Mode& m, unsigned value) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
  t.filterMode = (cudaTextureFilterMode)m.filter, t.mipmapFilterMode = (cudaTextureFilterMode)m.between;
  t.normalizedCoords = is_normalized(k), t.disableTrilinearOptimization = m.plain;
  t.mipmapLevelBias = m.bias, t.minMipmapLevelClamp = m.low, t.maxMipmapLevelClamp = m.high, t.maxAnisotropy = value;
  return t;
}
static std::vector<float> read(cudaTextureObject_t object, int op, const std::vector<Query>& q) {
  const int n = (int)q.size();
  Query* from = 0;
  unsigned* out = 0;
  ok(cudaMalloc((void**)&from, n * sizeof(Query)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, n * 16), "cudaMalloc");
  ok(cudaMemcpy(from, q.data(), n * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy");
  LAUNCH(read_all<float4>, n)(object, from, out, op, 0, n);
  std::vector<float> host(4 * (size_t)n);
  ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  ok(cudaMemcpy(host.data(), out, n * 16, cudaMemcpyDeviceToHost), "cudaMemcpy");
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return host;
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
static std::vector<Query> queries(const Kind& k, int n) {
  const bool normalized = is_normalized(k);
  std::vector<Query> q;
  state = 777;
  for (int i = 0; i < n; i++) {
    Query one = Query();
    one.x = part(), one.y = part(), one.z = part();
    if (!normalized) one.x *= k.w, one.y *= k.h ? k.h : 1, one.z *= k.d ? k.d : 1;
    if (k.flags & kCube) {
      one.x = 2 * one.x - 1, one.y = 2 * one.y - 1, one.z = 2 * one.z - 1;
      float* const at[] = {&one.x, &one.y, &one.z};
      *at[i % 3] = i & 8 ? 1.0f : -1.0f; // over all faces
    }
    one.layer = k.op == FETCH1D ? i % k.w : i % 3;
    one.level = (float)i * (k.levels + 1) / n - 0.5f;
    for (int a = 0; a < 3; a++) { // from less than a texel to the whole side, and from round to long
      const float size = (k.flags & kCube ? 2.0f : 1.0f) / (normalized ? k.w : 1);
      one.dx[a] = (part() - 0.5f) * size, one.dx[a] *= (float)(1 << draw() % 7); // one draw after the other
      one.dy[a] = (part() - 0.5f) * size, one.dy[a] *= (float)(1 << draw() % 5);
    }
    q.push_back(one);
  }
  return q;
}

static int number = 0;
// One mode of one resource with every value. `several`: with a value over 1 it takes several samples, and the emulator must reject it.
static void group(const char* set, const Resource& r, const Mode& m, bool several) {
  const std::vector<Query> q = queries(r.k, 512);
  for (const unsigned value : kValues) {
    const cudaTextureDesc t = description(r.k, m, value);
    cudaTextureObject_t object = 0;
    const cudaError_t e = cudaCreateTextureObject(&object, &r.desc, &t, 0);
    const char* const filters[] = {"point", "linear"};
    printf("%d %s/%s/%s/%s%s/%g/%g-%g %u ", number++, set, r.k.name, filters[m.filter], filters[m.between], m.plain ? "/plain" : "", m.bias, m.low, m.high, value);
    if (e) {
      printf("error %d\n", (int)e);
      continue;
    }
    cudaTextureDesc back;
    ok(cudaGetTextureObjectTextureDesc(&back, object), "cudaGetTextureObjectTextureDesc");
    printf("taken %u ", back.maxAnisotropy);
    if (several && kEmulator && value > 1) printf("%s\n", rejected(object, r.k.op, q[0]) ? "rejected" : "accepted");
    else printf("%016llx\n", digest(read(object, r.k.op, q)));
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  }
}
// The weights that a footprint of L x 1 texels, centred on the edge between columns 31 and 32, gives to the columns: in 1/16384.
static void pattern(int filter) {
  const Kind k = {"", G2D, 64, 64, 0, 1, 0};
  std::vector<Query> q;
  for (int length = 1; length <= 20; length++) {
    Query one = Query();
    one.x = 0.5f, one.y = 32.5f / 64, one.dx[0] = length / 64.0f, one.dy[1] = 1 / 64.0f;
    q.push_back(one);
  }
  std::vector<std::vector<char>> refused(sizeof kValues / sizeof *kValues, std::vector<char>(q.size()));
  std::vector<std::vector<float>> weights(sizeof kValues / sizeof *kValues, std::vector<float>(q.size() * 64));
  for (int column = 0; column < 64; column += 4) {
    const Resource r(k, 0, column);
    for (size_t v = 0; v < weights.size(); v++) {
      cudaTextureDesc t = description(k, {filter, 0, 0, 0, 0, 9}, kValues[v]);
      t.normalizedCoords = 1;
      cudaTextureObject_t object = 0;
      ok(cudaCreateTextureObject(&object, &r.desc, &t, 0), "cudaCreateTextureObject");
      if (kEmulator && kValues[v] > 1) {
        for (size_t i = 0; i < q.size() && !column; i++) refused[v][i] = rejected(object, G2D, q[i]);
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
        continue;
      }
      const std::vector<float> got = read(object, G2D, q);
      for (size_t i = 0; i < q.size(); i++)
        for (int c = 0; c < 4; c++) weights[v][i * 64 + column + c] = got[4 * i + c];
      ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
    }
  }
  for (size_t i = 0; i < q.size(); i++)
    for (size_t v = 0; v < weights.size(); v++) {
      printf("%d weights/%s/%d %u ", number++, filter ? "linear" : "point", (int)i + 1, kValues[v]);
      if (kEmulator && kValues[v] > 1) {
        printf("%s\n", refused[v][i] ? "rejected" : "accepted");
        continue;
      }
      const char* between = "";
      for (int c = 0; c < 64; c++) {
        const float w = weights[v][i * 64 + c] * 16384;
        if (w != floorf(w)) exit(5); // finer than the unit of the line
        if (w) printf("%s%d:%d", between, c - 32, (int)w), between = ",";
      }
      printf("\n");
    }
}

int main() {
  for (int k = 0; k < 13; k++) { // what the creation gives, and reads that name no level
    const Resource r(kTaken[k], k);
    for (int filter = 0; filter < 2; filter++) group("taken", r, {filter, filter, 0, 0.6f, 0, 9}, false);
  }
  const Mode biases[] = {{1, 1, 0, 0.2143f, 0, 9}, {0, 1, 0, -0.37f, 0, 9}, {1, 0, 0, 0.25f, 0, 9}, {0, 1, 0, 1.1f, 1.3f, 2.6f}, {1, 1, 0, NAN, 0, 9}, {0, 1, 1, 0.2143f, 0, 9}};
  for (const Kind& k : kLevels) {
    const Resource r(k, -1);
    for (int mode = 0; mode < 8; mode++) group("levels", r, {mode & 1, mode >> 1 & 1, mode >> 2, 0, 0, 9}, false);
    for (const Mode& m : biases) group("levels", r, m, false);
  }
  for (const Kind& k : kGradients) {
    const Resource r(k, -1);
    for (int mode = 0; mode < 8; mode++) group("gradients", r, {mode & 1, mode >> 1 & 1, mode >> 2, 0, 0, 9}, k.op != G1DL);
  }
  for (int k = 0; k < 13; k++) {
    const Resource r(kFlat[k], k < kFlatLinear ? -1 : k == kFlatLinear ? kLinear : kPitch);
    for (int filter = 0; filter < 2; filter++) group("gradients", r, {filter, 0, 0, 0, 0, 9}, k != kFlatLinear && r.k.op != G3D && r.k.op != G1DL);
  }
  pattern(0), pattern(1);
  return 0;
}
