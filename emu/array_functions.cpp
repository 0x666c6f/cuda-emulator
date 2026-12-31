// SPDX-License-Identifier: Apache-2.0
// Copies to and from CUDA arrays with the results and errors of a GB10 (tests/array_copies). The arrays themselves are in texture.cpp.
#include "array_functions.h"

#include <string.h>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>

#include "cuda_emu.h"
#include "runtime_state.h"
#include "surface.h"
#include "texture.h"

namespace {
using emu::ArrayView;

struct Memory {
  unsigned char* at;
  size_t pitch;
};
enum Way { To, From };

bool known(cudaMemcpyKind kind, Way way) { return kind == (way == To ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost) || kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDefault; }

void rows(unsigned char* to, size_t to_pitch, const unsigned char* from, size_t from_pitch, size_t width, size_t height) {
  for (size_t y = 0; y < height; y++) memmove(to + y * to_pitch, from + y * from_pitch, width);
}
cudaError_t plane(Way way, cudaArray_const_t array, size_t x, size_t y, Memory m, size_t width, size_t height, cudaMemcpyKind kind) {
  if (!width || !height) return cudaSuccess;
  ArrayView a;
  if (!emu::view_array(array, &a)) return cudaErrorInvalidResourceHandle;
  if (height > 1 && m.pitch < width) return cudaErrorInvalidPitchValue;
  if (!known(kind, way)) return cudaErrorInvalidMemcpyDirection;
  if (!m.at || (m.pitch && m.pitch < width)) return cudaErrorInvalidValue;
  if (x > a.pitch || width > a.pitch - x || y > a.rows || height > a.rows - y) return cudaErrorInvalidValue;
  unsigned char* const at = a.data + y * a.pitch + x;
  way == To ? rows(at, a.pitch, m.at, m.pitch, width, height) : rows(m.at, m.pitch, at, a.pitch, width, height);
  return cudaSuccess;
}
/* A number of bytes that goes on in the next row of the array: the rest of the first row, whole rows, and what is left. Each is a copy, and those before one that fails are done. */
template <class Copy>  // copy(row, column, bytes before it, bytes, rows)
cudaError_t pieces(size_t pitch, size_t x, size_t y, size_t bytes, Copy copy) {
  if (x > pitch) return cudaErrorInvalidValue;
  size_t done = 0;
  if (x) {
    const size_t n = std::min(bytes, pitch - x);
    if (n)  // right behind a row is the start of the next
      if (const cudaError_t e = copy(y, x, done, n, 1)) return e;
    done += n, y++;
  }
  if (const size_t n = (bytes - done) / pitch) {
    if (const cudaError_t e = copy(y, 0, done, pitch, n)) return e;
    done += n * pitch, y += n;
  }
  return done < bytes ? copy(y, 0, done, bytes - done, 1) : cudaSuccess;
}
cudaError_t line(Way way, cudaArray_const_t array, size_t x, size_t y, void* memory, size_t bytes, cudaMemcpyKind kind) {
  if (!bytes) return cudaSuccess;
  ArrayView a;
  if (!emu::view_array(array, &a)) return cudaErrorInvalidResourceHandle;
  if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return cudaSuccess;  // CUDA has no error for a kind that is none, and copies nothing
  if (!known(kind, way)) return cudaErrorInvalidMemcpyDirection;
  if (!memory) return cudaErrorInvalidValue;
  return pieces(a.pitch, x, y, bytes, [&](size_t row, size_t column, size_t before, size_t width, size_t height) {
    if (row > a.rows || height > a.rows - row) return cudaErrorInvalidValue;
    unsigned char *const at = a.data + row * a.pitch + column, *const m = static_cast<unsigned char*>(memory) + before;
    way == To ? memmove(at, m, width * height) : memmove(m, at, width * height);
    return cudaSuccess;
  });
}
/* The stream of an asynchronous copy, which is done when the call returns */
cudaError_t ready(cudaStream_t stream) {
  if (emu::rt::in_host_callback()) return cudaErrorNotPermitted;
  if (const cudaError_t e = emu::rt::validate_stream(stream)) return e;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (stream && cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) emu::stop("a copy with a CUDA array in a stream that records a graph");
  return cudaSuccess;
}
cudaError_t ready() { return emu::rt::in_host_callback() ? cudaErrorNotPermitted : cudaSuccess; }
template <class Copy>
cudaError_t copy(cudaError_t before, Copy body) { return emu::rt::record_error(before ? before : body()); }

struct Surfaces {
  struct Entry {
    cudaResourceDesc resource;
    std::unique_ptr<emu::Surface> surface;
  };
  std::mutex mutex;
  std::map<cudaSurfaceObject_t, Entry> live;
  cudaSurfaceObject_t without = 1ull << 63;  // names of those that a kernel cannot use
};
Surfaces& surfaces() {
  static Surfaces all;
  return all;
}
int kind_of(const ArrayView& a) {
  const bool layered = a.flags & cudaArrayLayered;
  if (a.flags & cudaArrayCubemap) return layered ? cudaSurfaceTypeCubemapLayered : cudaSurfaceTypeCubemap;
  if (layered) return a.extent.height ? cudaSurfaceType2DLayered : cudaSurfaceType1DLayered;
  return a.extent.depth ? cudaSurfaceType3D : a.extent.height ? cudaSurfaceType2D : cudaSurfaceType1D;
}
unsigned char* bytes_of(const void* p) { return static_cast<unsigned char*>(const_cast<void*>(p)); }
}  // namespace

extern "C" {
cudaError_t CUDARTAPI cudaMemcpy2DToArray(cudaArray_t dst, size_t x, size_t y, const void* src, size_t pitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return copy(ready(), [&] { return plane(To, dst, x, y, {bytes_of(src), pitch}, width, height, kind); });
}
cudaError_t CUDARTAPI cudaMemcpy2DFromArray(void* dst, size_t pitch, cudaArray_const_t src, size_t x, size_t y, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return copy(ready(), [&] { return plane(From, src, x, y, {bytes_of(dst), pitch}, width, height, kind); });
}
cudaError_t CUDARTAPI cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t x, size_t y, const void* src, size_t pitch, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return copy(ready(stream), [&] { return plane(To, dst, x, y, {bytes_of(src), pitch}, width, height, kind); });
}
cudaError_t CUDARTAPI cudaMemcpy2DFromArrayAsync(void* dst, size_t pitch, cudaArray_const_t src, size_t x, size_t y, size_t width, size_t height, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return copy(ready(stream), [&] { return plane(From, src, x, y, {bytes_of(dst), pitch}, width, height, kind); });
}
cudaError_t CUDARTAPI cudaMemcpyToArray(cudaArray_t dst, size_t x, size_t y, const void* src, size_t count, enum cudaMemcpyKind kind) {
  return copy(ready(), [&] { return line(To, dst, x, y, bytes_of(src), count, kind); });
}
cudaError_t CUDARTAPI cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t x, size_t y, size_t count, enum cudaMemcpyKind kind) {
  return copy(ready(), [&] { return line(From, src, x, y, dst, count, kind); });
}
cudaError_t CUDARTAPI cudaMemcpyToArrayAsync(cudaArray_t dst, size_t x, size_t y, const void* src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return copy(ready(stream), [&] { return line(To, dst, x, y, bytes_of(src), count, kind); });
}
cudaError_t CUDARTAPI cudaMemcpyFromArrayAsync(void* dst, cudaArray_const_t src, size_t x, size_t y, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  return copy(ready(stream), [&] { return line(From, src, x, y, dst, count, kind); });
}
cudaError_t CUDARTAPI cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t x, size_t y, cudaArray_const_t src, size_t sx, size_t sy, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return copy(ready(), [&]() -> cudaError_t {
    if (!width || !height) return cudaSuccess;
    ArrayView a, b;
    if (!emu::view_array(dst, &a) || !emu::view_array(src, &b)) return cudaErrorInvalidResourceHandle;
    if (kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
    if (x > a.pitch || width > a.pitch - x || y > a.rows || height > a.rows - y || sx > b.pitch || width > b.pitch - sx || sy > b.rows || height > b.rows - sy) return cudaErrorInvalidValue;
    rows(a.data + y * a.pitch + x, a.pitch, b.data + sy * b.pitch + sx, b.pitch, width, height);
    return cudaSuccess;
  });
}
cudaError_t CUDARTAPI cudaMemcpyArrayToArray(cudaArray_t dst, size_t x, size_t y, cudaArray_const_t src, size_t sx, size_t sy, size_t count, enum cudaMemcpyKind kind) {
  return copy(ready(), [&]() -> cudaError_t {
    if (!count) return cudaSuccess;
    ArrayView a, b;
    if (!emu::view_array(dst, &a) || !emu::view_array(src, &b)) return cudaErrorInvalidResourceHandle;
    if (kind != cudaMemcpyDeviceToDevice && kind != cudaMemcpyDefault) return cudaErrorInvalidMemcpyDirection;
    if (x > a.pitch || sx > b.pitch) return cudaErrorInvalidValue;
    if (sy > b.rows || count + sx > (b.rows - sy) * b.pitch) return cudaErrorInvalidValue;  // seen before the first piece, and a lack of room only at the piece without it
    return pieces(a.pitch, x, y, count, [&](size_t row, size_t column, size_t before, size_t width, size_t height) {
      if (row > a.rows || height > a.rows - row) return cudaErrorInvalidValue;
      memmove(a.data + row * a.pitch + column, b.data + sy * b.pitch + sx + before, width * height);
      return cudaSuccess;
    });
  });
}
cudaError_t CUDARTAPI cudaGetChannelDesc(struct cudaChannelFormatDesc* desc, cudaArray_const_t array) {
  ArrayView a;
  if (!desc) return emu::rt::record_error(cudaErrorInvalidValue);
  if (!emu::view_array(array, &a)) return emu::rt::record_error(cudaErrorInvalidResourceHandle);
  *desc = a.desc;
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaCreateSurfaceObject(cudaSurfaceObject_t* object, const struct cudaResourceDesc* resource) {
  if (!object || !resource || resource->resType != cudaResourceTypeArray) return emu::rt::record_error(cudaErrorInvalidValue);
  ArrayView a;
  if (!emu::view_array(resource->res.array.array, &a)) return emu::rt::record_error(cudaErrorInvalidResourceHandle);
  Surfaces& all = surfaces();
  const std::lock_guard<std::mutex> lock(all.mutex);
  // CUDA gives an object for an array without cudaArraySurfaceLoadStore too, and says nothing about its use. A kernel that uses it stops here.
  std::unique_ptr<emu::Surface> surface;
  if (a.flags & cudaArraySurfaceLoadStore) surface = std::make_unique<emu::Surface>(kind_of(a), a.data, a.pitch * a.rows * a.slices, int(a.texel), int(a.pitch / a.texel), int(a.rows), int(a.slices));
  *object = surface ? surface->object() : all.without++;
  all.live[*object] = {*resource, std::move(surface)};
  all.live[*object].resource.flags = 0;  // so it comes back
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaDestroySurfaceObject(cudaSurfaceObject_t object) {
  Surfaces& all = surfaces();
  const std::lock_guard<std::mutex> lock(all.mutex);
  all.live.erase(object);
  return cudaSuccess;
}
cudaError_t CUDARTAPI cudaGetSurfaceObjectResourceDesc(struct cudaResourceDesc* resource, cudaSurfaceObject_t object) {
  if (!resource) return emu::rt::record_error(cudaErrorInvalidDevice);  // so a GB10
  Surfaces& all = surfaces();
  const std::lock_guard<std::mutex> lock(all.mutex);
  const auto at = all.live.find(object);
  if (at == all.live.end()) return emu::rt::record_error(cudaErrorInvalidValue);
  *resource = at->second.resource;
  return cudaSuccess;
}
}
