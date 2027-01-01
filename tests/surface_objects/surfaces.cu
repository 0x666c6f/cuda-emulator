// SPDX-License-Identifier: Apache-2.0
// Surface objects over CUDA arrays: which arrays take one, what it says about itself, and what kernels write and read through it
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#ifdef CUDA_EMU_NVCC
static char shared_memory[4096];
#define LAUNCH(kernel, grid, block, ...) emu::shared_region(shared_memory, sizeof shared_memory), emu::run_grid(dim3(grid), dim3(block), 0, [=] { kernel(__VA_ARGS__); })
#else
#define LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif

static uint64_t digest(const void* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
  return h;
}
template <class T>
__device__ T value(unsigned i) {
  T v;
  for (unsigned b = 0; b < sizeof(T); b++) reinterpret_cast<unsigned char*>(&v)[b] = i * 29 + b * 53 + (i >> 5);
  return v;
}
struct Size { int w, h, d, flags; };

template <class T>
__global__ void fill(cudaSurfaceObject_t s, Size n) {
  for (unsigned i = blockIdx.x * 64 + threadIdx.x; i < unsigned(n.w) * (n.h ? n.h : 1) * (n.d ? n.d : 1); i += 64 * gridDim.x) {
    const int x = i % n.w * sizeof(T), y = i / n.w % (n.h ? n.h : 1), z = i / n.w / (n.h ? n.h : 1);
    const T v = value<T>(i);
    if (n.flags & cudaArrayCubemap) n.flags & cudaArrayLayered ? surfCubemapLayeredwrite(v, s, x, y, z) : surfCubemapwrite(v, s, x, y, z);
    else if (n.flags & cudaArrayLayered) n.h ? surf2DLayeredwrite(v, s, x, y, z) : surf1DLayeredwrite(v, s, x, z);
    else if (n.d) surf3Dwrite(v, s, x, y, z);
    else n.h ? surf2Dwrite(v, s, x, y) : surf1Dwrite(v, s, x);
  }
}
/* Two texels around, with the two modes for places outside */
template <class T>
__global__ void around(T* out, cudaSurfaceObject_t s, Size n) {
  const int columns = n.w + 4, i = blockIdx.x * 64 + threadIdx.x;
  if (i >= columns * 8 * 2) return;
  const int x = (i % columns - 2) * int(sizeof(T)), y = i / columns % 8 - 2, z = i % 3;
  const cudaSurfaceBoundaryMode mode = i >= columns * 8 ? cudaBoundaryModeClamp : cudaBoundaryModeZero;
  T v;
  if (n.flags & cudaArrayCubemap) n.flags & cudaArrayLayered ? surfCubemapLayeredread(&v, s, x, y, z, mode) : surfCubemapread(&v, s, x, y, z, mode);
  else if (n.flags & cudaArrayLayered) n.h ? surf2DLayeredread(&v, s, x, y, z, mode) : surf1DLayeredread(&v, s, x, z, mode);
  else if (n.d) surf3Dread(&v, s, x, y, z, mode);
  else n.h ? surf2Dread(&v, s, x, y, mode) : surf1Dread(&v, s, x, mode);
  out[i] = v;
}
static cudaResourceDesc resource(cudaArray_t a) {
  cudaResourceDesc r;
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  return r;
}

template <class T>
static void shape(const char* name, cudaChannelFormatDesc desc, Size n) {
  cudaArray_t array = nullptr;
  const int made = cudaMalloc3DArray(&array, &desc, make_cudaExtent(n.w, n.h, n.d), n.flags | cudaArraySurfaceLoadStore);
  cudaSurfaceObject_t s = 0;
  cudaResourceDesc r = resource(array), back;
  const int e = cudaCreateSurfaceObject(&s, &r);
  memset(&back, 7, sizeof back);
  const int g = cudaGetSurfaceObjectResourceDesc(&back, s);
  printf("%s: array %d, surface %d, there %d, asks %d, the same %d\n", name, made, e, s != 0, g, back.resType == r.resType && back.res.array.array == array && back.flags == 0);
  const int rows = n.h ? n.h : 1, slices = n.d ? n.d : 1;
  LAUNCH(fill<T>, 5, 64, s, n);
  std::vector<T> host(n.w * rows * slices), seen((n.w + 4) * 8 * 2);
  cudaMemcpy3DParms p{};
  p.srcArray = array, p.dstPtr = make_cudaPitchedPtr(host.data(), n.w * sizeof(T), n.w * sizeof(T), rows), p.extent = make_cudaExtent(n.w, rows, slices), p.kind = cudaMemcpyDeviceToHost;
  const int c = cudaMemcpy3D(&p);
  T* out;
  cudaMalloc(&out, seen.size() * sizeof(T));
  LAUNCH(around<T>, (seen.size() + 63) / 64, 64, out, s, n);
  cudaMemcpy(seen.data(), out, seen.size() * sizeof(T), cudaMemcpyDeviceToHost);
  printf("  written %016llx, read %016llx, copy %d, last %d, destroy %d\n", (unsigned long long)digest(host.data(), host.size() * sizeof(T)), (unsigned long long)digest(seen.data(), seen.size() * sizeof(T)), c,
         int(cudaGetLastError()), int(cudaDestroySurfaceObject(s)));
  cudaFree(out);
  cudaFreeArray(array);
}

int main() {
  const auto u = cudaChannelFormatKindUnsigned;
  const auto f = cudaChannelFormatKindFloat;
  shape<unsigned char>("line", cudaCreateChannelDesc(8, 0, 0, 0, u), {50, 0, 0, 0});
  shape<float>("plane", cudaCreateChannelDesc(32, 0, 0, 0, f), {19, 7, 0, 0});
  shape<uchar4>("plane of uchar4", cudaCreateChannelDesc(8, 8, 8, 8, u), {16, 16, 0, 0});
  shape<float4>("plane of float4", cudaCreateChannelDesc(32, 32, 32, 32, f), {9, 5, 0, 0});
  shape<unsigned short>("volume", cudaCreateChannelDesc(16, 0, 0, 0, u), {10, 6, 4, 0});
  shape<float2>("layers of lines", cudaCreateChannelDesc(32, 32, 0, 0, f), {12, 0, 5, cudaArrayLayered});
  shape<unsigned>("layers", cudaCreateChannelDesc(32, 0, 0, 0, u), {11, 5, 4, cudaArrayLayered});
  shape<unsigned char>("cube", cudaCreateChannelDesc(8, 0, 0, 0, u), {8, 8, 6, cudaArrayCubemap});
  shape<unsigned short>("layers of cubes", cudaCreateChannelDesc(16, 0, 0, 0, u), {4, 4, 12, cudaArrayCubemap | cudaArrayLayered});

  cudaArray_t plain, good, gather;
  const cudaChannelFormatDesc d = cudaCreateChannelDesc(32, 0, 0, 0, f);
  cudaMallocArray(&plain, &d, 8, 8);
  cudaMallocArray(&good, &d, 8, 8, cudaArraySurfaceLoadStore);
  cudaMallocArray(&gather, &d, 8, 8, cudaArraySurfaceLoadStore | cudaArrayTextureGather);
  cudaMipmappedArray_t levels;
  cudaMallocMipmappedArray(&levels, &d, make_cudaExtent(16, 16, 0), 3, cudaArraySurfaceLoadStore);
  cudaArray_t level;
  cudaGetMipmappedArrayLevel(&level, levels, 1);
  float* memory;
  cudaMalloc(&memory, 4096);
  const auto say = [&](const char* name, int e) { printf("%s: %d, last %d\n", name, e, int(cudaGetLastError())); };
  const auto make = [&](const char* name, cudaResourceDesc r) {
    cudaSurfaceObject_t s = 0;
    const int e = cudaCreateSurfaceObject(&s, &r);
    printf("%s: %d, last %d, there %d\n", name, e, int(cudaGetLastError()), s != 0);
    if (!e) cudaDestroySurfaceObject(s);
  };
  make("an array without the flag", resource(plain));
  make("with the flag for gather too", resource(gather));
  make("a level", resource(level));
  make("no array", resource(nullptr));
  cudaResourceDesc r = resource(good);
  r.flags = 1;
  make("flags", r);
  r = resource(good);
  r.resType = cudaResourceTypeMipmappedArray, r.res.mipmap.mipmap = levels;
  make("levels", r);
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypeLinear, r.res.linear.devPtr = memory, r.res.linear.desc = d, r.res.linear.sizeInBytes = 1024;
  make("memory", r);
  memset(&r, 0, sizeof r);
  r.resType = cudaResourceTypePitch2D, r.res.pitch2D.devPtr = memory, r.res.pitch2D.desc = d, r.res.pitch2D.width = 8, r.res.pitch2D.height = 8, r.res.pitch2D.pitchInBytes = 256;
  make("memory with a pitch", r);
  r = resource(good);
  r.resType = cudaResourceType(9);
  make("a type that is none", r);
  cudaSurfaceObject_t s = 0, t = 0;
  r = resource(good);
  say("nowhere to put it", cudaCreateSurfaceObject(nullptr, &r));
  say("no description", cudaCreateSurfaceObject(&s, nullptr));
  say("two of one array", cudaCreateSurfaceObject(&s, &r) + cudaCreateSurfaceObject(&t, &r));
  printf("their names differ: %d\n", s != t);
  r.flags = 6;
  cudaSurfaceObject_t with = 0;
  cudaResourceDesc back;
  cudaCreateSurfaceObject(&with, &r);
  cudaGetSurfaceObjectResourceDesc(&back, with);
  printf("flags that come back: %u\n", back.flags);
  cudaDestroySurfaceObject(with);
  say("asked for nothing", cudaGetSurfaceObjectResourceDesc(nullptr, s));
  say("destroy", cudaDestroySurfaceObject(s) + cudaDestroySurfaceObject(t));
  say("destroy 0", cudaDestroySurfaceObject(0));
  say("ask 0", cudaGetSurfaceObjectResourceDesc(&r, 0));
}
