// Resource views: which ones CUDA takes and what is read through them. One line for each view: its name, the error or the view that CUDA gives
// back, and a digest of the words that reads give, also of layers, levels and places outside the view. On a GB10 this makes views.txt; CTest compares the emulator.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "fetch.cuh"

#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif

static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
struct Kind {
  const char* name;
  int op, w, h, d, levels, flags;
};
const Kind kKinds[] = {{"1d", T1D, 8, 0, 0, 1, 0},
                       {"2d", T2D, 8, 4, 0, 1, 0},
                       {"3d", T3D, 8, 4, 4, 1, 0},
                       {"1dlayered", T1DL, 8, 0, 5, 1, cudaArrayLayered},
                       {"2dlayered", T2DL, 8, 4, 5, 1, cudaArrayLayered},
                       {"cube", CUBE, 4, 4, 6, 1, cudaArrayCubemap},
                       {"cubelayered", CUBEL, 4, 4, 18, 1, cudaArrayCubemap | cudaArrayLayered},
                       {"1dmip", L1D, 8, 0, 0, 4, 0},
                       {"2dmip", L2D, 8, 4, 0, 4, 0},
                       {"3dmip", L3D, 8, 4, 4, 4, 0},
                       {"2dlayeredmip", L2DL, 8, 4, 5, 3, cudaArrayLayered},
                       {"cubemip", LCUBE, 4, 4, 6, 3, cudaArrayCubemap},
                       {"cubelayeredmip", LCUBEL, 4, 4, 12, 3, cudaArrayCubemap | cudaArrayLayered},
                       {"linear", FETCH1D, 32, 0, 0, 1, 0},
                       {"pitch", T2D, 8, 4, 0, 1, 0}};
constexpr int kLinear = 13, kPitch = 14;
struct Format {
  const char* name;
  int bits, channels, kind, view; // the last: its cudaResourceViewFormat
};
static Format format(int i) { // the view formats 1 to 24 in the order of cudaResourceViewFormat
  static const char* const names[] = {"u8", "s8", "u16", "s16", "u32", "s32", "f16", "f32"};
  static const int bits[] = {8, 8, 16, 16, 32, 32, 16, 32}, kinds[] = {1, 0, 1, 0, 1, 0, 2, 2}, channels[] = {1, 2, 4};
  return {names[i / 3], bits[i / 3], channels[i % 3], kinds[i / 3], i + 1};
}
static int side(int n, int l) { return n >> l ? n >> l : 1; }

struct Resource {
  Kind k;
  Format f;
  cudaResourceDesc desc;
  cudaArray_t array = 0;
  cudaMipmappedArray_t mipmap = 0;
  void* memory = 0;
  Resource(int kind, const Format& form, bool numbers) : k(kKinds[kind]), f(form) {
    const cudaChannelFormatDesc c = cudaCreateChannelDesc(f.bits, f.channels > 1 ? f.bits : 0, f.channels > 2 ? f.bits : 0, f.channels > 2 ? f.bits : 0, (cudaChannelFormatKind)f.kind);
    const size_t texel = f.bits / 8 * f.channels;
    memset(&desc, 0, sizeof desc);
    unsigned state = 12345;
    const auto fill = [&](size_t bytes) { // small numbers, so that a texel tells where it is; or any bits but NaN and infinity
      std::vector<unsigned char> t(bytes);
      for (size_t i = 0; i < bytes; i++) {
        state = state * 1103515245u + 12345u;
        t[i] = numbers ? (unsigned char)((state >> 16) & (i % 2 ? 0xBBu : 0xFFu)) : (unsigned char)(state >> 16);
      }
      return t;
    };
    if (kind == kLinear || kind == kPitch) {
      const size_t row = kind == kPitch ? 256 : k.w * texel, bytes = row * (kind == kPitch ? k.h : 1);
      const std::vector<unsigned char> t = fill(bytes);
      ok(cudaMalloc((void**)&memory, bytes), "cudaMalloc");
      ok(cudaMemcpy(memory, t.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
      if (kind == kLinear) {
        desc.resType = cudaResourceTypeLinear;
        desc.res.linear.devPtr = memory, desc.res.linear.desc = c, desc.res.linear.sizeInBytes = bytes;
      } else {
        desc.resType = cudaResourceTypePitch2D;
        desc.res.pitch2D.devPtr = memory, desc.res.pitch2D.desc = c, desc.res.pitch2D.width = k.w, desc.res.pitch2D.height = k.h, desc.res.pitch2D.pitchInBytes = row;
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
      std::vector<unsigned char> t = fill(w * h * d * texel);
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr = make_cudaPitchedPtr(t.data(), w * texel, w, h);
      p.dstArray = to, p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
      ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
    }
  }
  ~Resource() {
    if (array) ok(cudaFreeArray(array), "cudaFreeArray");
    if (mipmap) ok(cudaFreeMipmappedArray(mipmap), "cudaFreeMipmappedArray");
    if (memory) ok(cudaFree(memory), "cudaFree");
  }
  cudaResourceViewDesc whole() const { // the view that changes nothing
    cudaResourceViewDesc v;
    memset(&v, 0, sizeof v);
    v.format = (cudaResourceViewFormat)f.view, v.width = k.w, v.height = k.h, v.depth = k.d, v.lastMipmapLevel = k.levels - 1;
    if (k.flags & cudaArrayLayered) v.lastLayer = k.d / (k.flags & cudaArrayCubemap ? 6 : 1) - 1;
    return v;
  }
};

static int number = 0, only = -1;
static void line(const Resource& r, const char* what, const cudaResourceViewDesc* v, int read = 0, int filter = 0, float low = 0, float high = 9, int seamless = 0) {
  cudaTextureDesc t;
  memset(&t, 0, sizeof t);
  const bool normalized = r.k.levels > 1 || r.k.flags & cudaArrayCubemap;
  for (int i = 0; i < 3; i++) t.addressMode[i] = cudaAddressModeClamp;
  t.readMode = (cudaTextureReadMode)read, t.filterMode = t.mipmapFilterMode = (cudaTextureFilterMode)filter;
  t.normalizedCoords = normalized, t.minMipmapLevelClamp = low, t.maxMipmapLevelClamp = high, t.seamlessCubemap = seamless;
  cudaTextureObject_t object = 0;
  /* CUDA also takes layers that the array does not have, and reads what lies there. That is no result to compare, and the emulator stops: the
   * abort test view_layers has that. */
  const unsigned long long faces = r.k.flags & cudaArrayCubemap ? 6 : 1; // the first layer of a layered cubemap is a face, and the others are cubes
  if (v && r.k.flags & cudaArrayLayered && v->firstLayer <= v->lastLayer && v->firstLayer + (v->lastLayer - (unsigned long long)v->firstLayer + 1) * faces > (unsigned)r.k.d) {
#ifdef __CUDACC__
    ok(cudaCreateTextureObject(&object, &r.desc, &t, v), "cudaCreateTextureObject");
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
#endif
    printf("%d %s %s outside\n", number++, r.k.name, what);
    return;
  }
  const cudaError_t e = cudaCreateTextureObject(&object, &r.desc, &t, v);
  printf("%d %s %s ", number++, r.k.name, what);
  if (e) {
    printf("error %d\n", (int)e);
    return;
  }
  const bool plain = !r.array && !r.mipmap;
  cudaResourceViewDesc back;
  memset(&back, 0x55, sizeof back);
  const cudaError_t e2 = cudaGetTextureObjectResourceViewDesc(&back, object);
  const bool same = !e2 && v && !memcmp(&back, v, sizeof back);
  std::vector<Query> q;
  const int depth = r.k.flags || !r.k.d ? 1 : r.k.d;
  for (int layer = -1; layer < (r.k.flags & cudaArrayLayered ? r.k.d + 2 : 0); layer++)
    for (int level = 0; level < (r.k.levels > 1 ? 2 * r.k.levels + 2 : 1); level++)
      for (int z = 0; z < depth; z++)
        for (int y = 0; y < (r.k.h ? r.k.h : 1); y++)
          for (int x = -1; x <= r.k.w; x++) {
            Query one = Query();
            one.x = x + 0.75f, one.y = y + 0.5f, one.z = z + 0.5f, one.layer = r.k.op == FETCH1D ? x : layer, one.level = (float)level * 0.5f;
            if (normalized) one.x /= r.k.w, one.y /= r.k.h ? r.k.h : 1, one.z /= depth;
            if (r.k.flags & cudaArrayCubemap) { // over all faces
              one.x = 2 * one.x - 1, one.y = 2 * one.y - 1, one.z = 1;
              if (x % 3 == 0) one.z = -one.z;
              if (y == 1) one.z = one.x, one.x = x % 2 ? 1.0f : -1.0f;
              if (y == 2) one.z = one.y, one.y = x % 2 ? 1.0f : -1.0f;
            }
            q.push_back(one);
          }
  const int n = (int)q.size();
  Query* from = 0;
  unsigned* out = 0;
  ok(cudaMalloc((void**)&from, n * sizeof(Query)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, n * 16), "cudaMalloc");
  ok(cudaMemcpy(from, q.data(), n * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy");
  LAUNCH(read_all<uint4>, n)(object, from, out, r.k.op, 0, n);
  std::vector<unsigned> host(4 * (size_t)n);
  ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  ok(cudaMemcpy(host.data(), out, n * 16, cudaMemcpyDeviceToHost), "cudaMemcpy");
  unsigned long long h = 0xCBF29CE484222325ull;
  for (const unsigned w : host)
    for (int b = 0; b < 32; b += 8) h = (h ^ (w >> b & 255u)) * 0x100000001B3ull;
  char given[80] = "same";
  if (!v || plain) snprintf(given, sizeof given, "%s", e2 ? "error" : "unset"); // it gives no error, and what it writes is not set
  else if (e2) snprintf(given, sizeof given, "error-%d", (int)e2); // what cudaGetTextureObjectResourceViewDesc gives
  else if (!same) snprintf(given, sizeof given, "%d,%d,%d,%d,%d-%d,%d-%d,%u", (int)back.format, (int)back.width, (int)back.height, (int)back.depth, (int)back.firstMipmapLevel, (int)back.lastMipmapLevel, (int)back.firstLayer, (int)back.lastLayer, back.reserved[0]);
  printf("%s %016llx\n", given, h);
  if (number - 1 == only)
    for (int i = 0; i < n; i++) printf("  %g %g %g %d %g: %08x %08x %08x %08x\n", q[i].x, q[i].y, q[i].z, q[i].layer, q[i].level, host[4 * i], host[4 * i + 1], host[4 * i + 2], host[4 * i + 3]);
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
}

int main(int argc, char** argv) {
  if (argc > 1) only = atoi(argv[1]); // the words of this line too
  char name[120];
  const Format plain = format(6); // u16
  for (int kind = 0; kind < 15; kind++) { // the size, the levels and the layers of a view
    const Resource r(kind, plain, false);
    const cudaResourceViewDesc whole = r.whole();
    line(r, "without", 0);
    cudaResourceViewDesc v = whole;
    memset(&v, 0, sizeof v);
    line(r, "zeros", &v);
    line(r, "whole", &whole);
    v = whole, v.format = cudaResViewFormatNone;
    line(r, "none", &v);
    v = whole, v.reserved[0] = 1;
    line(r, "reserved", &v);
    const auto sizes = [&](const char* what, size_t cudaResourceViewDesc::*part) {
      const size_t n = whole.*part, tries[] = {0, 1, n - 1, n + 1, n / 2, 4 * n};
      for (const size_t to : tries) {
        if (to == n || to > 1000) continue;
        v = whole, v.*part = to;
        snprintf(name, sizeof name, "%s=%d", what, (int)to);
        line(r, name, &v);
      }
    };
    sizes("width", &cudaResourceViewDesc::width), sizes("height", &cudaResourceViewDesc::height), sizes("depth", &cudaResourceViewDesc::depth);
    const int levels = r.k.levels, layers = (int)whole.lastLayer + 1;
    for (int a = 0; a <= levels + 1; a++)
      for (int b = 0; b <= levels + 1; b++) {
        v = whole, v.firstMipmapLevel = a, v.lastMipmapLevel = b;
        snprintf(name, sizeof name, "levels%d-%d", a, b);
        line(r, name, &v, 0, 0, 0, 9);
        if (levels > 1) snprintf(name, sizeof name, "levels%d-%d/clamped", a, b), line(r, name, &v, 1, 1, 0.75f, 1.5f);
      }
    for (int a = 0; a <= layers + 1; a++)
      for (int b = 0; b <= layers + 1; b++) {
        v = whole, v.firstLayer = a, v.lastLayer = b;
        snprintf(name, sizeof name, "layers%d-%d", a, b);
        line(r, name, &v);
      }
    if (layers > 1 && r.k.flags & cudaArrayCubemap)
      for (int a = layers + 2; a <= r.k.d; a++)
        for (int b = a; b < a + 3; b++) {
          v = whole, v.firstLayer = a, v.lastLayer = b;
          snprintf(name, sizeof name, "layers%d-%d", a, b);
          line(r, name, &v);
        }
    v = whole, v.firstLayer = v.lastLayer = ~0u;
    line(r, "layers-1--1", &v);
    v = whole, v.firstMipmapLevel = v.lastMipmapLevel = ~0u;
    line(r, "levels-1--1", &v);
    if (levels > 1 && layers > 1) {
      v = whole, v.firstLayer = v.lastLayer = 1, v.firstMipmapLevel = 1, v.lastMipmapLevel = 2;
      line(r, "layers1-1/levels1-2", &v), line(r, "layers1-1/levels1-2/linear", &v, 1, 1);
    }
  }
  for (int from = 0; from < 24; from++) { // every format seen as every other
    const Resource r(1, format(from), true);
    for (int to = 0; to <= 25; to++) {
      cudaResourceViewDesc v = r.whole();
      v.format = (cudaResourceViewFormat)(to == 25 ? 0x23 : to);
      const Format f = to && to < 25 ? format(to - 1) : r.f;
      for (int mode = 0; mode < 4; mode++) { // elements and fractions, without and with a filter
        snprintf(name, sizeof name, "%sx%d-as-%sx%d%s%s%s", r.f.name, r.f.channels, to == 0 ? "none:" : to == 25 ? "0x23:" : "", f.channels, f.name, mode & 1 ? "/normalized" : "", mode & 2 ? "/linear" : "");
        line(r, name, &v, mode & 1, mode >> 1);
      }
    }
  }
  for (int from = 0; from < 24; from += 5)
    for (int kind = 0; kind < 15; kind++) { // formats of one size on every kind of resource
      const Resource r(kind, format(from), true);
      for (int to = 1; to < 25; to++) {
        const Format f = format(to - 1);
        if (f.bits * f.channels != r.f.bits * r.f.channels) continue;
        cudaResourceViewDesc v = r.whole();
        v.format = (cudaResourceViewFormat)to;
        snprintf(name, sizeof name, "%sx%d-as-%d%s", r.f.name, r.f.channels, f.channels, f.name);
        line(r, name, &v);
      }
    }
  return 0;
}
