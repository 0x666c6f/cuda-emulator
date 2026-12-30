// Derivatives on cubemaps with sides around 16,384 texels: which mipmap level they give, also where they leave the face. Such a cubemap takes gigabytes on a GPU,
// but only squares of 48 texels around the places that are read are written, so the emulator uses a few megabytes. On a GB10 this makes gb10.txt.
//   gradient [SIDE]: with a side, the words of its reads
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#ifndef GRADIENT_SEED
#define GRADIENT_SEED 16384u
#endif
#ifdef __CUDACC__
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#ifndef CHANGE
#define CHANGE(reads, n)
#endif
constexpr int kReads = 1024, kLevels = 6, kSquare = 48;
static unsigned state = GRADIENT_SEED;
static unsigned draw(unsigned n) { return state = state * 1664525u + 1013904223u, (state >> 8) % n; }
static float number(int e) { return ldexpf((float)((int)draw(2097153) - 1048576), e - 20); } // up to 2^e
static void ok(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  printf("%s: error %d\n", what, (int)e);
  exit(3);
}
struct Read {
  float at[3], dx[3], dy[3];
};
__global__ void read_all(cudaTextureObject_t t, const Read* reads, float* out, bool layered, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Read& q = reads[i];
  const float4 dx = make_float4(q.dx[0], q.dx[1], q.dx[2], 0), dy = make_float4(q.dy[0], q.dy[1], q.dy[2], 0);
  out[i] = layered ? texCubemapLayeredGrad<float>(t, q.at[0], q.at[1], q.at[2], 0, dx, dy) : texCubemapGrad<float>(t, q.at[0], q.at[1], q.at[2], dx, dy);
}
/* Places along each side of a face, from 0 to 1: the middle, elsewhere, and close to the edges, where a small move leaves the face. Faces have their axes in
 * different orders and directions: these lie the same way from both ends, and each goes with each. */
constexpr float kPlaces[] = {0.0005f, 0.28125f, 0.5f, 0.71875f, 0.9995f};

static void side_of(int n, bool layered, const Read* reads, float* out, bool words) {
  const cudaChannelFormatDesc c = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeMipmappedArray;
  ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &c, make_cudaExtent(n, n, 6), kLevels, cudaArrayCubemap | (layered ? cudaArrayLayered : 0)), "cudaMallocMipmappedArray");
  for (int l = 0; l < kLevels; l++) {
    cudaArray_t level;
    ok(cudaGetMipmappedArrayLevel(&level, r.res.mipmap.mipmap, l), "cudaGetMipmappedArrayLevel");
    const int side = n >> l;
    for (int face = 0; face < 6; face++)
      for (const float u : kPlaces)
        for (const float v : kPlaces) {
          unsigned char texels[kSquare * kSquare];
          for (unsigned char& t : texels) t = (unsigned char)(l * 40 + draw(40)); // the level shows
          cudaMemcpy3DParms p;
          memset(&p, 0, sizeof p);
          const auto corner = [&](float at) { return (size_t)std::min(std::max((int)(at * side) - kSquare / 2, 0), side - kSquare); };
          p.srcPtr = make_cudaPitchedPtr(texels, kSquare, kSquare, kSquare), p.dstArray = level, p.dstPos = make_cudaPos(corner(u), corner(v), face);
          p.extent = make_cudaExtent(kSquare, kSquare, 1), p.kind = cudaMemcpyHostToDevice;
          ok(cudaMemcpy3D(&p), "cudaMemcpy3D");
        }
  }
  for (int way = 0; way < 3; way++) { // no filter, one between levels, and both
    cudaTextureDesc t;
    memset(&t, 0, sizeof t);
    for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
    t.normalizedCoords = 1, t.readMode = cudaReadModeNormalizedFloat, t.maxMipmapLevelClamp = 99;
    t.filterMode = way == 2 ? cudaFilterModeLinear : cudaFilterModePoint, t.mipmapFilterMode = way ? cudaFilterModeLinear : cudaFilterModePoint;
    cudaTextureObject_t object = 0;
    ok(cudaCreateTextureObject(&object, &r, &t, 0), "cudaCreateTextureObject");
    LAUNCH(read_all, kReads)(object, reads, out, layered, kReads);
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    unsigned host[kReads];
    ok(cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost), "cudaMemcpy");
    unsigned long long digest = 14695981039346656037ull;
    for (const unsigned word : host)
      for (int i = 0; i < 32; i += 8) digest = (digest ^ (word >> i & 255)) * 1099511628211ull;
    printf("%s/%d/%s %016llx\n", layered ? "layered" : "cube", n, way == 0 ? "point" : way == 1 ? "between" : "linear", digest);
    for (int i = 0; words && i < kReads; i++) printf("  %d %08x\n", i, host[i]);
    ok(cudaDestroyTextureObject(object), "cudaDestroyTextureObject");
  }
  ok(cudaFreeMipmappedArray(r.res.mipmap.mipmap), "cudaFreeMipmappedArray");
}
#ifndef GRADIENT_SIDES
#define GRADIENT_SIDES 8191, 16383, 16384, 16385, 17001, 20011, 32767, 32768
#endif
static int gradients(int only) {
  Read* from = 0;
  float* out = 0;
  ok(cudaMalloc((void**)&from, kReads * sizeof(Read)), "cudaMalloc");
  ok(cudaMalloc((void**)&out, kReads * sizeof(float)), "cudaMalloc");
  for (const int n : {GRADIENT_SIDES}) {
    std::vector<Read> all(kReads);
    for (Read& q : all) {
      const int axis = (int)draw(3), a = (axis + 1) % 3, b = (axis + 2) % 3;
      q.at[axis] = draw(2) ? 1.0f : -1.0f;
      for (const int i : {a, b}) { // up to 8 texels of the first level from a place
        q.at[i] = 2 * kPlaces[draw(5)] - 1;
        q.at[i] += number(4) / (float)n;
      }
      const int size = -(int)draw(15), thin = size - (int)draw(4);
      for (int i = 0; i < 3; i++) {
        q.dx[i] = number(size);
        q.dy[i] = number(thin);
      }
      if (draw(2)) q.dx[axis] = q.dy[axis] = 0;
    }
    CHANGE(all, n)
    ok(cudaMemcpy(from, all.data(), kReads * sizeof(Read), cudaMemcpyHostToDevice), "cudaMemcpy");
    for (int layered = 0; layered < 2; layered++)
      if (!only || only == n) side_of(n, layered, from, out, only == n);
  }
  ok(cudaFree(from), "cudaFree");
  ok(cudaFree(out), "cudaFree");
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return gradients(argc > 1 ? atoi(argv[1]) : 0); }
#endif
