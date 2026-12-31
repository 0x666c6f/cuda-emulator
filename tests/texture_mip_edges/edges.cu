// Reads without a filter a few steps of FP32 around the edges of a texture and of its texels, on each mipmap level, in shares of a side, with all four address modes: whether they
// give the border, and else which texel. Texels tell their level and place. On a GB10 this makes gb10.txt, a digest of 1,024 reads a line.   edges [LINE]: the words of that line too.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#ifndef EDGE_SEED
#define EDGE_SEED 651u
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef MODE_OF // replay.cpp asks for wrong textures and levels with these
#define MODE_OF(mode) mode
#define LEVEL_OF(level, levels) level
#endif

constexpr int kReads = 1024;
constexpr int kSides[] = {2, 3, 5, 7, 16, 33, 100, 255, 1000, 1023, 4095, 8192, 8193, 10000, 12345, 16384};
enum Axis { LINE_X, PLANE_X, PLANE_Y, VOLUME_Z, AXES };
struct Read {
  float at, level;
};
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
static unsigned state = EDGE_SEED;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static float from_bits(unsigned u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static unsigned bits_of(float f) {
  unsigned u;
  memcpy(&u, &f, 4);
  return u;
}
/* A place a few steps from an edge: half of them at the ends of the side or a whole side away, the others between two texels. */
static float place(int n) {
  const int outer[] = {0, n, -n, 2 * n};
  const bool end = draw(2);
  const int which = (int)draw(4), inner = (int)draw((unsigned)n + 1), steps = (int)draw(19) - 9;
  const float v = (float)(end ? outer[which] : inner) / (float)n;
  if (v != 0) return from_bits(bits_of(v) + (unsigned)steps);
  const float small[] = {0, 1e-45f, 0x1p-127f, 0x1p-126f, 0x1p-64f, 0x1p-30f, 0x1p-24f, 0x1p-23f, 0x1p-22f, 0x1p-21f, 0x1p-20f, 0x1p-19f};
  const float s = small[draw(12)];
  return draw(2) ? -s : s;
}
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float2* out, int axis, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& r = reads[i];
  out[i] = axis == LINE_X ? tex1DLod<float2>(t, r.at, r.level) : axis == PLANE_X ? tex2DLod<float2>(t, r.at, 0.5f, r.level)
           : axis == PLANE_Y ? tex2DLod<float2>(t, 0.5f, r.at, r.level) : tex3DLod<float2>(t, 0.5f, 0.5f, r.at, r.level);
}
static int edges(int only) {
  Read* from = 0;
  float2* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float2)), "cudaMalloc");
  int line = 0;
  for (const int side : kSides)
    for (int axis = 0; axis < AXES; axis++) {
      int levels = 1;
      while (side >> levels) levels++;
      const cudaExtent size = axis == LINE_X ? make_cudaExtent(side, 0, 0) : axis == PLANE_X ? make_cudaExtent(side, 1, 0) : axis == PLANE_Y ? make_cudaExtent(1, side, 0) : make_cudaExtent(1, 1, side);
      const cudaChannelFormatDesc c = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindFloat);
      cudaResourceDesc of;
      memset(&of, 0, sizeof of);
      of.resType = cudaResourceTypeMipmappedArray;
      ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &c, size, levels, 0), "cudaMallocMipmappedArray");
      for (int l = 0; l < levels; l++) {
        const int n = side >> l;
        std::vector<float2> texels(n);
        for (int i = 0; i < n; i++) texels[i] = make_float2((float)(i + 1), (float)(l + 1));
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        ok(cudaGetMipmappedArrayLevel(&p.dstArray, of.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
        const size_t w = axis <= PLANE_X ? n : 1, h = axis == PLANE_Y ? n : 1, d = axis == VOLUME_Z ? n : 1;
        p.srcPtr = make_cudaPitchedPtr(texels.data(), w * sizeof(float2), w, h), p.extent = make_cudaExtent(w, h, d), p.kind = cudaMemcpyHostToDevice;
        ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
      }
      for (int mode = 0; mode < 4; mode++, line++) {
        cudaTextureDesc t;
        memset(&t, 0, sizeof t);
        for (auto& m : t.addressMode) m = cudaAddressModeClamp;
        t.addressMode[axis == PLANE_Y ? 1 : axis == VOLUME_Z ? 2 : 0] = MODE_OF((cudaTextureAddressMode)mode);
        t.borderColor[0] = -3, t.borderColor[1] = -5; // no texel has these
        t.normalizedCoords = 1, t.maxMipmapLevelClamp = 99;
        cudaTextureObject_t object = 0;
        ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
        std::vector<Read> reads(kReads);
        for (Read& r : reads) {
          const int l = draw(8) ? 1 + (int)draw((unsigned)levels - 1) : 0; // mostly a smaller level
          r.at = place(side >> l);
          r.level = (float)LEVEL_OF(l, levels);
        }
        ok(cudaMemcpy(from, reads.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
        LAUNCH(read_all, kReads)(object, from, out, axis, kReads);
        ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        std::vector<float2> got(kReads);
        ok(cudaMemcpy(got.data(), out, kReads * sizeof(float2), cudaMemcpyDeviceToHost), "cudaMemcpy");
        unsigned long long digest = 14695981039346656037ull;
        int border = 0, beside = 0; // reads of the border on a smaller level, and of the first or last texel there
        for (int i = 0; i < kReads; i++) {
          for (const float word : {got[i].x, got[i].y})
            for (int b = 0; b < 32; b += 8) digest = (digest ^ (bits_of(word) >> b & 255)) * 1099511628211ull;
          if (reads[i].level < 1) continue;
          border += got[i].x == -3, beside += got[i].x == 1 || got[i].x == (float)(side >> (int)reads[i].level);
        }
        const char *const axes[] = {"line-x", "plane-x", "plane-y", "volume-z"}, *const modes[] = {"wrap", "clamp", "mirror", "border"};
        printf("%s/%d/levels%d/%s %d %d %016llx\n", axes[axis], side, levels, modes[mode], border, beside, digest);
        for (int i = 0; line == only && i < kReads; i++) printf("  %a %g: %g %g\n", reads[i].at, reads[i].level, got[i].x, got[i].y);
        ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
      }
      ok(cudaFreeMipmappedArray(of.res.mipmap.mipmap), "cudaFreeMipmappedArray");
    }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return edges(argc > 1 ? atoi(argv[1]) : -1); }
#endif
