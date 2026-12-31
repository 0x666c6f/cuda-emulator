#ifndef SURFACE_OBJECT_LIFECYCLE_CASES_H
#define SURFACE_OBJECT_LIFECYCLE_CASES_H

#include <stddef.h>
#include <stdint.h>

namespace surf_lifecycle {

struct LayoutCase {
  const char* name;
  int kind;
  size_t ext_w, ext_h, ext_d;
  unsigned int flags;
  size_t w, h, d;
  size_t wx0, wy0, wz0;
  size_t ww, wh, wd;
};

constexpr LayoutCase kCases[7] = {
    {"1D", cudaSurfaceType1D, 11, 0, 0, cudaArraySurfaceLoadStore,
     11, 1, 1, 3, 0, 0, 5, 1, 1},
    {"2D", cudaSurfaceType2D, 9, 7, 0, cudaArraySurfaceLoadStore,
     9, 7, 1, 2, 2, 0, 4, 3, 1},
    {"3D", cudaSurfaceType3D, 7, 6, 5, cudaArraySurfaceLoadStore,
     7, 6, 5, 2, 1, 1, 3, 3, 2},
    {"1DLayered", cudaSurfaceType1DLayered, 13, 0, 6, cudaArraySurfaceLoadStore | cudaArrayLayered,
     13, 1, 6, 4, 0, 2, 5, 1, 3},
    {"2DLayered", cudaSurfaceType2DLayered, 8, 6, 5, cudaArraySurfaceLoadStore | cudaArrayLayered,
     8, 6, 5, 2, 1, 1, 4, 3, 3},
    {"Cubemap", cudaSurfaceTypeCubemap, 6, 6, 6, cudaArraySurfaceLoadStore | cudaArrayCubemap,
     6, 6, 6, 1, 2, 2, 3, 2, 3},
    {"CubemapLayered", cudaSurfaceTypeCubemapLayered, 5, 5, 12,
     cudaArraySurfaceLoadStore | cudaArrayCubemap | cudaArrayLayered,
     5, 5, 12, 1, 1, 4, 3, 2, 5},
};

__host__ __device__ inline unsigned char bg_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(1 + ((x * 29 + y * 53 + z * 89 + b * 17 + 3) % 125));
}

__host__ __device__ inline unsigned char write_byte(size_t x, size_t y, size_t z, size_t b) {
  return static_cast<unsigned char>(129 + ((x * 41 + y * 67 + z * 97 + b * 23 + 13) % 125));
}

}  // namespace surf_lifecycle

#endif
