// Shared GB10 + public main (e4d27c4d) capture for 20 separate-array D2D cases with valid handles.
// Compiles unchanged with nvcc -arch=sm_121a (CUDA 13.5) and with g++ against installed cuda_emulator.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "api.h"
#include "cuda_builtins.h"
#include "cuda_runtime_api.h"
#include "texture_types.h"
#endif

namespace {

struct Probe {
  const char* id;
  int kind;
  size_t s_ew, s_eh, s_ed;
  size_t d_ew, d_eh, d_ed;
  unsigned int flags;
  size_t sw, sh, sd;
  size_t dw, dh, dd;
  int src_elem, dst_elem;
  size_t sx, sy, sz;
  size_t dx, dy, dz;
  size_t cw, ch, cd;
};

constexpr Probe kProbes[20] = {
    {"valid-2D-baseline", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 4, 0, 2, 2, 0, 4, 3, 1},
    {"src-x-oob-1D", cudaSurfaceType1D, 13, 0, 0, 11, 0, 0, cudaArraySurfaceLoadStore,
     13, 1, 1, 11, 1, 1, 4, 4, 9, 0, 0, 3, 0, 0, 5, 1, 1},
    {"dst-x-oob-1D", cudaSurfaceType1D, 13, 0, 0, 11, 0, 0, cudaArraySurfaceLoadStore,
     13, 1, 1, 11, 1, 1, 4, 4, 4, 0, 0, 7, 0, 0, 5, 1, 1},
    {"src-y-oob-2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 7, 0, 2, 2, 0, 4, 3, 1},
    {"dst-y-oob-2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 4, 0, 2, 5, 0, 4, 3, 1},
    {"src-z-oob-3D", cudaSurfaceType3D, 9, 8, 7, 7, 6, 5, cudaArraySurfaceLoadStore,
     9, 8, 7, 7, 6, 5, 4, 4, 3, 2, 6, 2, 1, 1, 3, 3, 2},
    {"dst-z-oob-3D", cudaSurfaceType3D, 9, 8, 7, 7, 6, 5, cudaArraySurfaceLoadStore,
     9, 8, 7, 7, 6, 5, 4, 4, 3, 2, 3, 2, 1, 4, 3, 3, 2},
    {"src-layer-oob-2DLayered", cudaSurfaceType2DLayered, 10, 8, 7, 8, 6, 5,
     cudaArraySurfaceLoadStore | cudaArrayLayered,
     10, 8, 7, 8, 6, 5, 4, 4, 3, 3, 5, 2, 1, 1, 4, 3, 3},
    {"dst-layer-oob-2DLayered", cudaSurfaceType2DLayered, 10, 8, 7, 8, 6, 5,
     cudaArraySurfaceLoadStore | cudaArrayLayered,
     10, 8, 7, 8, 6, 5, 4, 4, 3, 3, 2, 2, 1, 3, 4, 3, 3},
    {"src-face-oob-Cubemap", cudaSurfaceTypeCubemap, 8, 8, 6, 6, 6, 6,
     cudaArraySurfaceLoadStore | cudaArrayCubemap,
     8, 8, 6, 6, 6, 6, 4, 4, 3, 4, 4, 1, 2, 2, 3, 2, 3},
    {"dst-face-oob-Cubemap", cudaSurfaceTypeCubemap, 8, 8, 6, 6, 6, 6,
     cudaArraySurfaceLoadStore | cudaArrayCubemap,
     8, 8, 6, 6, 6, 6, 4, 4, 3, 4, 1, 1, 2, 4, 3, 2, 3},
    {"src-face-oob-CubemapLayered", cudaSurfaceTypeCubemapLayered, 7, 7, 18, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     7, 7, 18, 5, 5, 12, 4, 4, 2, 3, 14, 1, 1, 4, 3, 2, 5},
    {"dst-face-oob-CubemapLayered", cudaSurfaceTypeCubemapLayered, 7, 7, 18, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     7, 7, 18, 5, 5, 12, 4, 4, 2, 3, 7, 1, 1, 8, 3, 2, 5},
    {"mismatch-elem-4B-to-2B", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 2, 3, 4, 0, 2, 2, 0, 4, 3, 1},
    {"mismatch-elem-2B-to-8B", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 2, 8, 3, 4, 0, 2, 2, 0, 4, 3, 1},
    {"zero-width-2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 4, 0, 2, 2, 0, 0, 3, 1},
    {"zero-height-2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 4, 0, 2, 2, 0, 4, 0, 1},
    {"zero-depth-3D", cudaSurfaceType3D, 9, 8, 7, 7, 6, 5, cudaArraySurfaceLoadStore,
     9, 8, 7, 7, 6, 5, 4, 4, 3, 2, 3, 2, 1, 1, 3, 3, 0},
    {"nonzero-dst-y-1D", cudaSurfaceType1D, 13, 0, 0, 11, 0, 0, cudaArraySurfaceLoadStore,
     13, 1, 1, 11, 1, 1, 4, 4, 4, 0, 0, 3, 1, 0, 5, 1, 1},
    {"nonzero-src-z-2D", cudaSurfaceType2D, 11, 9, 0, 9, 7, 0, cudaArraySurfaceLoadStore,
     11, 9, 1, 9, 7, 1, 4, 4, 3, 4, 1, 2, 2, 0, 4, 3, 1},
};

static void must_ok(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "Setup error %d at %s\n", int(err), what);
    std::exit(2);
  }
}

static cudaChannelFormatDesc channel_for_bytes(int bytes) {
  switch (bytes) {
    case 2: return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKindUnsigned);
    case 4: return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
    case 8: return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindUnsigned);
    default: std::exit(2);
  }
}

template <class T>
__device__ T read_cell(int kind, cudaSurfaceObject_t obj, int x_bytes, int y, int z) {
  switch (kind) {
    case cudaSurfaceType1D: return surf1Dread<T>(obj, x_bytes, cudaBoundaryModeTrap);
    case cudaSurfaceType2D: return surf2Dread<T>(obj, x_bytes, y, cudaBoundaryModeTrap);
    case cudaSurfaceType3D: return surf3Dread<T>(obj, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceType1DLayered: return surf1DLayeredread<T>(obj, x_bytes, z, cudaBoundaryModeTrap);
    case cudaSurfaceType2DLayered: return surf2DLayeredread<T>(obj, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceTypeCubemap: return surfCubemapread<T>(obj, x_bytes, y, z, cudaBoundaryModeTrap);
    case cudaSurfaceTypeCubemapLayered: return surfCubemapLayeredread<T>(obj, x_bytes, y, z, cudaBoundaryModeTrap);
    default: return T{};
  }
}

#ifdef __CUDACC__
template <class T>
__global__ void read_all_kernel(int kind, cudaSurfaceObject_t surf, int w, int h, int d, T* out) {
  if (threadIdx.x != 0) return;
  size_t idx = 0;
  for (int z = 0; z < d; ++z)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        out[idx++] = read_cell<T>(kind, surf, x * int(sizeof(T)), y, z);
}
#endif

template <class T>
static std::vector<unsigned char> snapshot_typed(int kind, cudaArray_t arr, size_t w, size_t h, size_t d) {
  constexpr size_t elem = sizeof(T);
  const size_t total = w * h * d;
  std::vector<T> vals(total);
#ifdef __CUDACC__
  cudaResourceDesc res{};
  res.resType = cudaResourceTypeArray;
  res.res.array.array = arr;
  cudaSurfaceObject_t surf = 0;
  must_ok(cudaCreateSurfaceObject(&surf, &res), "cudaCreateSurfaceObject");
  T* d_out = nullptr;
  must_ok(cudaMalloc(&d_out, total * sizeof(T)), "cudaMalloc");
  read_all_kernel<T><<<1, 1>>>(kind, surf, int(w), int(h), int(d), d_out);
  must_ok(cudaGetLastError(), "kernel launch");
  must_ok(cudaDeviceSynchronize(), "sync");
  must_ok(cudaMemcpy(vals.data(), d_out, total * sizeof(T), cudaMemcpyDeviceToHost), "D2H out");
  must_ok(cudaFree(d_out), "cudaFree");
  must_ok(cudaDestroySurfaceObject(surf), "cudaDestroySurfaceObject");
#else
  std::vector<unsigned char> staged(total * elem, 0);
  cudaMemcpy3DParms d2h{};
  d2h.srcArray = arr;
  d2h.dstPtr = make_cudaPitchedPtr(staged.data(), w * elem, w, h);
  d2h.extent = make_cudaExtent(w, h, d);
  d2h.kind = cudaMemcpyDeviceToHost;
  must_ok(cudaMemcpy3D(&d2h), "D2H snapshot");
  emu::Surface surface(kind, staged.data(), staged.size(), int(elem), int(w), int(h), int(d));
  const cudaSurfaceObject_t obj = surface.object();
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    size_t idx = 0;
    for (size_t z = 0; z < d; ++z)
      for (size_t y = 0; y < h; ++y)
        for (size_t x = 0; x < w; ++x)
          vals[idx++] = read_cell<T>(kind, obj, int(x * elem), int(y), int(z));
  });
#endif
  std::vector<unsigned char> out(total * elem);
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

static std::vector<unsigned char> snapshot_array(int kind, cudaArray_t arr, int elem, size_t w, size_t h, size_t d) {
  if (elem == 2) return snapshot_typed<unsigned short>(kind, arr, w, h, d);
  if (elem == 4) return snapshot_typed<unsigned>(kind, arr, w, h, d);
  if (elem == 8) return snapshot_typed<uint2>(kind, arr, w, h, d);
  std::exit(2);
}

static void run_probe(const Probe& pr) {
  cudaChannelFormatDesc sdesc = channel_for_bytes(pr.src_elem);
  cudaChannelFormatDesc ddesc = channel_for_bytes(pr.dst_elem);
  cudaArray_t src_arr = nullptr, dst_arr = nullptr;
  must_ok(cudaMalloc3DArray(&src_arr, &sdesc, make_cudaExtent(pr.s_ew, pr.s_eh, pr.s_ed), pr.flags), "malloc src");
  must_ok(cudaMalloc3DArray(&dst_arr, &ddesc, make_cudaExtent(pr.d_ew, pr.d_eh, pr.d_ed), pr.flags), "malloc dst");

  std::vector<unsigned char> src_init(pr.sw * pr.sh * pr.sd * size_t(pr.src_elem));
  for (size_t i = 0; i < src_init.size(); ++i) src_init[i] = static_cast<unsigned char>(0x91u + ((i * 31 + 5) % 70));
  std::vector<unsigned char> dst_init(pr.dw * pr.dh * pr.dd * size_t(pr.dst_elem));
  for (size_t i = 0; i < dst_init.size(); ++i) dst_init[i] = static_cast<unsigned char>(0x21u + ((i * 19 + 3) % 70));

  cudaMemcpy3DParms h2d{};
  h2d.srcPtr = make_cudaPitchedPtr(src_init.data(), pr.sw * size_t(pr.src_elem), pr.sw, pr.sh);
  h2d.dstArray = src_arr;
  h2d.extent = make_cudaExtent(pr.sw, pr.sh, pr.sd);
  h2d.kind = cudaMemcpyHostToDevice;
  must_ok(cudaMemcpy3D(&h2d), "H2D src");

  h2d.srcPtr = make_cudaPitchedPtr(dst_init.data(), pr.dw * size_t(pr.dst_elem), pr.dw, pr.dh);
  h2d.dstArray = dst_arr;
  h2d.extent = make_cudaExtent(pr.dw, pr.dh, pr.dd);
  must_ok(cudaMemcpy3D(&h2d), "H2D dst");

  const auto src_before = snapshot_array(pr.kind, src_arr, pr.src_elem, pr.sw, pr.sh, pr.sd);
  const auto dst_before = snapshot_array(pr.kind, dst_arr, pr.dst_elem, pr.dw, pr.dh, pr.dd);
  if (src_before != src_init || dst_before != dst_init) std::exit(3);

  cudaMemcpy3DParms d2d{};
  d2d.srcArray = src_arr;
  d2d.srcPos = make_cudaPos(pr.sx, pr.sy, pr.sz);
  d2d.dstArray = dst_arr;
  d2d.dstPos = make_cudaPos(pr.dx, pr.dy, pr.dz);
  d2d.extent = make_cudaExtent(pr.cw, pr.ch, pr.cd);
  d2d.kind = cudaMemcpyDeviceToDevice;

#ifdef __CUDACC__
  (void)cudaGetLastError();
#endif
  const int got_err = int(cudaMemcpy3D(&d2d));
#ifdef __CUDACC__
  (void)cudaGetLastError();
#endif
#ifdef FAULT_WRITE_ON_REJECT
  if (got_err != 0) {
    std::vector<unsigned char> mut = dst_init;
    mut[0] ^= 1;
    cudaMemcpy3DParms m{};
    m.srcPtr = make_cudaPitchedPtr(mut.data(), pr.dw * size_t(pr.dst_elem), pr.dw, pr.dh);
    m.dstArray = dst_arr;
    m.extent = make_cudaExtent(pr.dw, pr.dh, pr.dd);
    m.kind = cudaMemcpyHostToDevice;
    must_ok(cudaMemcpy3D(&m), "fault write");
  }
#endif

  const auto src_after = snapshot_array(pr.kind, src_arr, pr.src_elem, pr.sw, pr.sh, pr.sd);
  const auto dst_after = snapshot_array(pr.kind, dst_arr, pr.dst_elem, pr.dw, pr.dh, pr.dd);

  size_t src_writes = 0, dst_writes = 0;
  for (size_t i = 0; i < src_before.size(); ++i) if (src_after[i] != src_before[i]) src_writes++;
  for (size_t i = 0; i < dst_before.size(); ++i) if (dst_after[i] != dst_before[i]) dst_writes++;

  std::printf("%s %d %zu %zu\n", pr.id, got_err, src_writes, dst_writes);

  must_ok(cudaFreeArray(dst_arr), "free dst");
  must_ok(cudaFreeArray(src_arr), "free src");
}

}  // namespace

int main() {
#ifndef __CUDACC__
  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
#endif
  for (const auto& pr : kProbes) run_probe(pr);
  return 0;
}
