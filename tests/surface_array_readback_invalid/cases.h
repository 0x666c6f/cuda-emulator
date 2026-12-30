#pragma once

#include <cstdio>
#include <cstdlib>

namespace {

constexpr size_t kGuard = 64;

struct Probe {
  const char* id;
  int kind;
  size_t ext_w, ext_h, ext_d;
  unsigned int flags;
  size_t w, h, d;
  int elem_bytes;
  // cudaMemcpy3D readback parameters under test:
  size_t src_x, src_y, src_z;
  size_t dst_x, dst_y, dst_z;
  size_t copy_w, copy_h, copy_d;
  size_t pitch;          // 0 means pass 0; else exact pitch in bytes
  size_t xsize;          // dstPtr.xsize
  size_t ysize;          // dstPtr.ysize
  bool null_host_ptr;
  bool set_both_src;
  bool set_both_dst;
};

// One valid baseline, 16 rejected calls and three zero-extent no-ops.
constexpr Probe kProbes[] = {
    {"valid-2D-baseline", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 2, 2, 1, 4, 3, 1, 8 * 4 + 23, 8, 6, false, false, false},

    {"src-x-oob-1D", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 4, 7, 0, 0, 1, 0, 0, 5, 1, 1, 9 * 4 + 19, 9, 3, false, false, false},

    {"src-y-oob-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 5, 0, 1, 1, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, false, false, false},

    {"src-z-oob-3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 4, 2, 1, 4, 1, 1, 1, 3, 3, 2, 6 * 4 + 17, 6, 5, false, false, false},

    {"src-layer-oob-2DLayered", cudaSurfaceType2DLayered, 8, 6, 5, cudaArraySurfaceLoadStore | cudaArrayLayered,
     8, 6, 5, 4, 2, 1, 3, 1, 1, 1, 4, 3, 3, 7 * 4 + 29, 7, 5, false, false, false},

    {"src-face-oob-Cubemap", cudaSurfaceTypeCubemap, 6, 6, 6, cudaArraySurfaceLoadStore | cudaArrayCubemap,
     6, 6, 6, 4, 1, 2, 4, 1, 1, 1, 3, 2, 3, 6 * 4 + 31, 6, 5, false, false, false},

    {"src-face-oob-CubemapLayered", cudaSurfaceTypeCubemapLayered, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     5, 5, 12, 4, 1, 1, 8, 1, 1, 1, 3, 2, 5, 5 * 4 + 11, 5, 4, false, false, false},

    {"dst-pitch-oob-2D-4B", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 6, 1, 0, 4, 3, 1, 8 * 4, 8, 6, false, false, false},

    {"dst-pitch-1byte-oob-1D-8B", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 8, 3, 0, 0, 2, 0, 0, 5, 1, 1, (2 + 5) * 8 - 1, 9, 3, false, false, false},

    {"dst-y-oob-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 4, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, false, false, false},

    {"zero-width-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 1, 0, 0, 3, 1, 8 * 4 + 23, 8, 6, false, false, false},

    {"zero-height-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 1, 0, 4, 0, 1, 8 * 4 + 23, 8, 6, false, false, false},

    {"zero-depth-3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 4, 2, 1, 1, 1, 1, 1, 3, 3, 0, 6 * 4 + 17, 6, 5, false, false, false},

    {"zero-pitch-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 0, 0, 0, 4, 3, 1, 0, 8, 6, false, false, false},

    {"zero-ysize-3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 4, 2, 1, 1, 1, 1, 0, 3, 3, 2, 6 * 4 + 17, 6, 0, false, false, false},

    {"null-dst-ptr-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 1, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, true, false, false},

    {"dual-src-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 1, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, false, true, false},

    {"dual-dst-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 0, 1, 1, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, false, false, true},

    {"nonzero-src-y-1D", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 4, 3, 1, 0, 1, 0, 0, 5, 1, 1, 9 * 4 + 19, 9, 3, false, false, false},

    {"nonzero-src-z-2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 4, 2, 2, 1, 1, 1, 0, 4, 3, 1, 8 * 4 + 23, 8, 6, false, false, false},
};

static void must_ok(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "Setup CUDA error %d at %s\n", int(err), what);
    std::exit(1);
  }
}

static cudaChannelFormatDesc channel_for_bytes(int bytes) {
  if (bytes == 4) return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
  if (bytes == 8) return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindUnsigned);
  std::exit(2);
}

template <class T>
__device__ void write_one(int kind, cudaSurfaceObject_t surf, T val) {
  switch (kind) {
    case cudaSurfaceType1D: surf1Dwrite(val, surf, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceType2D: surf2Dwrite(val, surf, 0, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceType3D: surf3Dwrite(val, surf, 0, 0, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceType1DLayered: surf1DLayeredwrite(val, surf, 0, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceType2DLayered: surf2DLayeredwrite(val, surf, 0, 0, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceTypeCubemap: surfCubemapwrite(val, surf, 0, 0, 0, cudaBoundaryModeTrap); break;
    case cudaSurfaceTypeCubemapLayered: surfCubemapLayeredwrite(val, surf, 0, 0, 0, cudaBoundaryModeTrap); break;
    default: break;
  }
}

}  // namespace
