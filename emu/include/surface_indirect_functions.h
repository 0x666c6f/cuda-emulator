#ifndef CUDA_EMULATOR_SURFACE_INDIRECT_FUNCTIONS_H
#define CUDA_EMULATOR_SURFACE_INDIRECT_FUNCTIONS_H

#include <type_traits>
#include "cuda_emu.h"
#include "surface.h"

namespace emu::surface {
// CUDA's surface payloads, restricted to vector types available in this build.
template<class T>
using Result = std::enable_if_t<
    std::is_same_v<T, char> || std::is_same_v<T, signed char> || std::is_same_v<T, unsigned char> ||
    std::is_same_v<T, short> || std::is_same_v<T, unsigned short> || std::is_same_v<T, int> ||
    std::is_same_v<T, unsigned> || std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long> ||
#ifdef CUDA_EMU_ENABLE_VECTORS
    std::is_same_v<T, char1> || std::is_same_v<T, uchar1> || std::is_same_v<T, short1> ||
    std::is_same_v<T, ushort1> || std::is_same_v<T, int1> || std::is_same_v<T, uint1> ||
    std::is_same_v<T, longlong1> || std::is_same_v<T, ulonglong1> || std::is_same_v<T, float1> ||
    std::is_same_v<T, char2> || std::is_same_v<T, uchar2> || std::is_same_v<T, ushort2> ||
    std::is_same_v<T, int2> || std::is_same_v<T, longlong2> || std::is_same_v<T, ulonglong2> ||
    std::is_same_v<T, char4> || std::is_same_v<T, uchar4> || std::is_same_v<T, short4> ||
    std::is_same_v<T, ushort4> || std::is_same_v<T, int4> ||
#endif
#if defined(CUDA_EMU_SHORT2) || defined(CUDA_EMU_ENABLE_VECTORS)
    std::is_same_v<T, short2> ||
#endif
    std::is_same_v<T, float> || std::is_same_v<T, uint2> || std::is_same_v<T, uint4> ||
    std::is_same_v<T, float2> || std::is_same_v<T, float4>>;
}  // namespace emu::surface

template<class T>
static __device__ inline emu::surface::Result<T> surf1Dread(T* out, cudaSurfaceObject_t s, int x,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType1D, x, 0, 0, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surf1Dread(cudaSurfaceObject_t s, int x, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surf1Dread(&result, s, x, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surf1Dwrite(T value, cudaSurfaceObject_t s, int x,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType1D, x, 0, 0, mode, &value, sizeof(T), true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surf2Dread(T* out, cudaSurfaceObject_t s, int x, int y,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType2D, x, y, 0, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surf2Dread(cudaSurfaceObject_t s, int x, int y, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surf2Dread(&result, s, x, y, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surf2Dwrite(T value, cudaSurfaceObject_t s, int x, int y,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType2D, x, y, 0, mode, &value, sizeof(T), true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surf3Dread(T* out, cudaSurfaceObject_t s, int x, int y, int z,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType3D, x, y, z, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surf3Dread(cudaSurfaceObject_t s, int x, int y, int z, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surf3Dread(&result, s, x, y, z, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surf3Dwrite(T value, cudaSurfaceObject_t s, int x, int y, int z,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType3D, x, y, z, mode, &value, sizeof(T), true, true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surf1DLayeredread(T* out, cudaSurfaceObject_t s, int x, int layer,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType1DLayered, x, 0, layer, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surf1DLayeredread(cudaSurfaceObject_t s, int x, int layer, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surf1DLayeredread(&result, s, x, layer, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surf1DLayeredwrite(T value, cudaSurfaceObject_t s, int x, int layer,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType1DLayered, x, 0, layer, mode, &value, sizeof(T), true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surf2DLayeredread(T* out, cudaSurfaceObject_t s, int x, int y, int layer,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType2DLayered, x, y, layer, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surf2DLayeredread(cudaSurfaceObject_t s, int x, int y, int layer, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surf2DLayeredread(&result, s, x, y, layer, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surf2DLayeredwrite(T value, cudaSurfaceObject_t s, int x, int y, int layer,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceType2DLayered, x, y, layer, mode, &value, sizeof(T), true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surfCubemapread(T* out, cudaSurfaceObject_t s, int x, int y, int face,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceTypeCubemap, x, y, face, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surfCubemapread(cudaSurfaceObject_t s, int x, int y, int face, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surfCubemapread(&result, s, x, y, face, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surfCubemapwrite(T value, cudaSurfaceObject_t s, int x, int y, int face,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceTypeCubemap, x, y, face, mode, &value, sizeof(T), true);
}

template<class T>
static __device__ inline emu::surface::Result<T> surfCubemapLayeredread(T* out, cudaSurfaceObject_t s, int x, int y, int layerface,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceTypeCubemapLayered, x, y, layerface, mode, out, sizeof(T), false);
}

template<class T>
static __device__ inline T surfCubemapLayeredread(cudaSurfaceObject_t s, int x, int y, int layerface, cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  T result;
  surfCubemapLayeredread(&result, s, x, y, layerface, mode);
  return result;
}

template<class T>
static __device__ inline emu::surface::Result<T> surfCubemapLayeredwrite(T value, cudaSurfaceObject_t s, int x, int y, int layerface,
    cudaSurfaceBoundaryMode mode = cudaBoundaryModeTrap) {
  emu::surface::transfer(s, cudaSurfaceTypeCubemapLayered, x, y, layerface, mode, &value, sizeof(T), true);
}

#endif
