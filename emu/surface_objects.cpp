// SPDX-License-Identifier: Apache-2.0
// Surface objects over CUDA arrays, for the runtime and the driver, with the results and errors of a GB10
// (tests/surface_objects). The arrays are in texture.cpp, the bindings that kernels read and write in surface.cpp.
#include "surface_objects.h"

#include <map>
#include <memory>
#include <mutex>

#include "cuda_emu.h"
#include "runtime_state.h"
#include "surface.h"
#include "surface_object_functions.h"
#include "texture.h"

namespace {
struct Table {
  struct Entry {
    cudaResourceDesc resource;
    std::unique_ptr<emu::Surface> surface;
  };
  std::mutex mutex;
  std::map<cudaSurfaceObject_t, Entry> live;
  cudaSurfaceObject_t without = 1ull << 63;  // names of those that a kernel cannot use
};
Table& table() {
  static Table all;
  return all;
}
int kind_of(const emu::ArrayView& a) {
  const bool layered = a.flags & cudaArrayLayered;
  if (a.flags & cudaArrayCubemap) return layered ? cudaSurfaceTypeCubemapLayered : cudaSurfaceTypeCubemap;
  if (layered) return a.extent.height ? cudaSurfaceType2DLayered : cudaSurfaceType1DLayered;
  return a.extent.depth ? cudaSurfaceType3D : a.extent.height ? cudaSurfaceType2D : cudaSurfaceType1D;
}
}  // namespace

cudaError_t emu::surface_objects::create(cudaSurfaceObject_t* object, const cudaResourceDesc* resource) {
  if (!object || !resource || resource->resType != cudaResourceTypeArray) return cudaErrorInvalidValue;
  ArrayView a;
  if (!view_array(resource->res.array.array, &a)) return cudaErrorInvalidResourceHandle;
  Table& all = table();
  const std::lock_guard<std::mutex> lock(all.mutex);
  // CUDA gives an object for an array without cudaArraySurfaceLoadStore too, and says nothing about its use. A kernel that uses it stops.
  std::unique_ptr<Surface> surface;
  if (a.flags & cudaArraySurfaceLoadStore)
    surface = std::make_unique<Surface>(kind_of(a), a.data, a.pitch * a.rows * a.slices, int(a.texel), int(a.pitch / a.texel), int(a.rows), int(a.slices));
  *object = surface ? surface->object() : all.without++;
  Table::Entry& entry = all.live[*object];
  entry = {*resource, std::move(surface)};
  entry.resource.flags = 0;  // so it comes back
  return cudaSuccess;
}

cudaError_t emu::surface_objects::destroy(cudaSurfaceObject_t object) {
  Table& all = table();
  const std::lock_guard<std::mutex> lock(all.mutex);
  all.live.erase(object);
  return cudaSuccess;
}

cudaError_t emu::surface_objects::resource(cudaResourceDesc* out, cudaSurfaceObject_t object) {
  if (!out) return cudaErrorInvalidDevice;  // so a GB10
  Table& all = table();
  const std::lock_guard<std::mutex> lock(all.mutex);
  const auto at = all.live.find(object);
  if (at == all.live.end()) return cudaErrorInvalidValue;
  *out = at->second.resource;
  return cudaSuccess;
}

extern "C" {
cudaError_t CUDARTAPI cudaCreateSurfaceObject(cudaSurfaceObject_t* object, const struct cudaResourceDesc* resource) {
  return emu::rt::record_error(emu::surface_objects::create(object, resource));
}
cudaError_t CUDARTAPI cudaDestroySurfaceObject(cudaSurfaceObject_t object) {
  return emu::rt::record_error(emu::surface_objects::destroy(object));
}
cudaError_t CUDARTAPI cudaGetSurfaceObjectResourceDesc(struct cudaResourceDesc* resource, cudaSurfaceObject_t object) {
  return emu::rt::record_error(emu::surface_objects::resource(resource, object));
}
}
