// SPDX-License-Identifier: Apache-2.0
// The functions of the runtime that CUDA has for kernels too, as a GB10 answers there. tests/device_runtime has what was measured.
// In runtime_core.cpp each of them comes here first if a kernel calls it. C++ kernels do so by CUDA's names, and those of PTX modules through system_ functions in ptx_modules.cpp.
#define CUDA_EMU_NO_KERNEL
#include <map>
#include <mutex>

#include "cuda_emu.h"
#include "device_launch.h"
#include "runtime_state.h"

namespace emu {
uint64_t grid_number();                                              // cuda_emu.cpp: that of the running grid
void behind_kernel(cudaStream_t stream, std::function<void()> work);  // and what comes when it is over, in the order of the calls. So all streams keep theirs, and an event has nothing to do

namespace rt {
namespace {
/* The last error of each thread of the block. The host does not see it, and the next launch begins without it */
struct ThreadError {
  uint64_t grid = 0;
  uint3 block{};
  cudaError_t error = cudaSuccess;
};
ThreadError& thread_error() {
  static thread_local ThreadError errors[1024];
  const uint3 t = B.cur->tid;
  ThreadError& mine = errors[(t.x + B.dims.x * (t.y + B.dims.y * t.z)) % 1024];
  const uint64_t grid = grid_number();
  if (mine.grid != grid || mine.block.x != B.idx.x || mine.block.y != B.idx.y || mine.block.z != B.idx.z) mine = {grid, B.idx, cudaSuccess};
  return mine;
}
bool copies(cudaMemcpyKind kind) { return kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDefault; }

/* Streams and events that kernels made and that are not destroyed yet */
using Live = std::map<const void*, bool>;
struct Tokens {
  std::mutex mutex;
  Live streams, events;
  uint64_t next = 0x10000;
};
Tokens& tokens() {
  static Tokens* const all = new Tokens;
  return *all;
}
void* made(Live Tokens::*which) {
  Tokens& all = tokens();
  const std::lock_guard<std::mutex> lock(all.mutex);
  void* const token = reinterpret_cast<void*>(uintptr_t(all.next += 16));
  (all.*which)[token] = true;
  return token;
}
void look(Live Tokens::*which, const void* token, const char* what, bool remove = false) {
  Tokens& all = tokens();
  const std::lock_guard<std::mutex> lock(all.mutex);
  if (remove ? !(all.*which).erase(token) : !(all.*which).count(token)) stop(what);
}
void look_at_stream(cudaStream_t stream) {
  if (uintptr_t(stream) > uintptr_t(cudaStreamFireAndForget)) look(&Tokens::streams, stream, "a kernel uses a stream that no kernel made, or that is destroyed");
}
}  // namespace

cudaError_t device_error(cudaError_t error) {
  if (error) thread_error().error = error;
  return error;
}
cudaError_t device_last_error(bool take) {
  ThreadError& mine = thread_error();
  const cudaError_t error = mine.error;
  if (take) mine.error = cudaSuccess;
  return error;
}

cudaError_t device_malloc(void** to, size_t bytes) {
  if (!to) return device_error(cudaErrorInvalidValue);
  if (!bytes) return device_error(cudaErrorInvalidValue);
  *to = malloc(bytes);
  return device_error(*to ? cudaSuccess : cudaErrorMemoryAllocation);
}
cudaError_t device_free(void* at) {
  free(at);
  return cudaSuccess;
}

cudaError_t device_copy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  if (!bytes) return cudaSuccess;  // whatever the rest is, here and below
  if (!copies(kind)) return device_error(cudaErrorInvalidMemcpyDirection);
  look_at_stream(stream);
  behind_kernel(stream, [=] { memmove(to, from, bytes); });
  return cudaSuccess;
}
static void rows(char* to, size_t to_pitch, size_t to_rows, const char* from, size_t from_pitch, size_t from_rows, cudaExtent size) {
  for (size_t z = 0; z < size.depth; z++)
    for (size_t y = 0; y < size.height; y++) memmove(to + (z * to_rows + y) * to_pitch, from + (z * from_rows + y) * from_pitch, size.width);
}
/* A GB10 looks at the pitch only if there is a second row, and at the rows of a slice only if there is a second slice. Positions it does not look at */
static bool fits(size_t pitch, size_t of_slice, cudaExtent size) { return (pitch >= size.width || (size.height == 1 && size.depth == 1)) && (of_slice >= size.height || size.depth == 1); }
cudaError_t device_copy_2d(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
  if (!width || !height) return cudaSuccess;
  if (!copies(kind)) return device_error(cudaErrorInvalidMemcpyDirection);
  if (!fits(to_pitch, height, {width, height, 1}) || !fits(from_pitch, height, {width, height, 1})) return device_error(cudaErrorInvalidPitchValue);
  look_at_stream(stream);
  behind_kernel(stream, [=] { rows(static_cast<char*>(to), to_pitch, height, static_cast<const char*>(from), from_pitch, height, {width, height, 1}); });
  return cudaSuccess;
}
cudaError_t device_copy_3d(const cudaMemcpy3DParms* given, cudaStream_t stream) {
  if (!given) stop("cudaMemcpy3DAsync from a kernel without parameters");
  const cudaMemcpy3DParms p = *given;
  if (p.srcArray || p.dstArray) stop("cudaMemcpy3DAsync from a kernel with an array");
  if (!p.extent.width || !p.extent.height || !p.extent.depth) return cudaSuccess;
  if (!copies(p.kind)) return device_error(cudaErrorInvalidMemcpyDirection);
  if (!fits(p.dstPtr.pitch, p.dstPtr.ysize, p.extent) || !fits(p.srcPtr.pitch, p.srcPtr.ysize, p.extent)) return device_error(cudaErrorInvalidPitchValue);
  look_at_stream(stream);
  const auto place = [](const cudaPitchedPtr& at, const cudaPos& pos) { return static_cast<char*>(at.ptr) + (pos.z * at.ysize + pos.y) * at.pitch + pos.x; };
  behind_kernel(stream, [=] { rows(place(p.dstPtr, p.dstPos), p.dstPtr.pitch, p.dstPtr.ysize, place(p.srcPtr, p.srcPos), p.srcPtr.pitch, p.srcPtr.ysize, p.extent); });
  return cudaSuccess;
}

static void only_zero(int value) {
  if (value & 0xFF) stop("a memory set from a kernel with another value than 0: with CUDA 13.5 a GB10 writes 0 all the same");
}
cudaError_t device_set(void* to, int value, size_t bytes, cudaStream_t stream) {
  if (!bytes) return cudaSuccess;
  only_zero(value);
  look_at_stream(stream);
  behind_kernel(stream, [=] { memset(to, 0, bytes); });
  return cudaSuccess;
}
cudaError_t device_set_3d(cudaPitchedPtr to, int value, cudaExtent size, cudaStream_t stream) {
  if (!size.width || !size.height || !size.depth) return cudaSuccess;
  if (!fits(to.pitch, to.ysize, size)) return device_error(cudaErrorInvalidValue);
  only_zero(value);
  look_at_stream(stream);
  behind_kernel(stream, [=] {
    for (size_t z = 0; z < size.depth; z++)
      for (size_t y = 0; y < size.height; y++) memset(static_cast<char*>(to.ptr) + (z * to.ysize + y) * to.pitch, 0, size.width);
  });
  return cudaSuccess;
}

cudaError_t device_stream(cudaStream_t* to, unsigned flags) {
  if (!to || flags > cudaStreamNonBlocking) return device_error(cudaErrorInvalidValue);
  *to = static_cast<cudaStream_t>(made(&Tokens::streams));
  return cudaSuccess;
}
cudaError_t device_stream_end(cudaStream_t stream) {
  if (!stream) return device_error(cudaErrorInvalidValue);
  look(&Tokens::streams, stream, "a kernel destroys a stream that no kernel made, or that is destroyed", true);
  return cudaSuccess;
}
cudaError_t device_event(cudaEvent_t* to, unsigned flags) {  // without cudaEventDisableTiming there is none in a kernel
  if (!to || (flags != cudaEventDisableTiming && flags != (cudaEventDisableTiming | cudaEventBlockingSync))) return device_error(cudaErrorInvalidValue);
  *to = static_cast<cudaEvent_t>(made(&Tokens::events));
  return cudaSuccess;
}
cudaError_t device_event_use(cudaEvent_t event, cudaStream_t stream, bool end) {
  if (!event) return device_error(cudaErrorInvalidValue);
  look_at_stream(stream);
  look(&Tokens::events, event, "a kernel uses an event that no kernel made, or that is destroyed", end);
  return cudaSuccess;
}

/* The limits have more numbers here than for the host, and an error does not become the last one */
bool device_limit(size_t* to, int limit, cudaError_t* said) {
  *said = cudaErrorInvalidValue;
  if (!to || limit < 0 || limit > 10) return true;
  if (limit == cudaLimitDevRuntimeSyncDepth || limit == 9) return *to = ~size_t(0), *said = cudaErrorUnsupportedLimit, true;
  *said = cudaSuccess;
  if (limit < 7) return false;  // as the host
  *to = limit == 7 ? 101376 : limit == 8 ? 0 : 48;
  return true;
}
}  // namespace rt
}  // namespace emu

/* The device-side launch of cuda_device_runtime_api.h (tests/device_launch_installed): cudaLaunchDevice checks a launch as a GB10 does (GPU gate 2345) and
 * keeps the error of the GPU thread in the store of device_error above. It does not run the child grid: a launch that a GB10 would run fails closed with
 * cudaErrorNotSupported. A launch with <<<>>> in a kernel runs its grid (device_launch.h). */
#include "cuda_device_runtime_api.h"

#include <map>
#include <memory>
#include <stdint.h>
#include <stdio.h>
#include <utility>
#include <vector>

namespace {

/* The parameter buffers of the grid that runs now, until the next one. The error of each GPU thread is the one of emu::rt::device_error above, which the
 * kernel's cudaGetLastError and cudaPeekAtLastError read, also for the runtime's other functions in kernels. */
struct Buffers {
  uint64_t launch = ~0ull;
  std::vector<std::unique_ptr<unsigned char[]>> list;
};
thread_local Buffers buffers;

std::vector<std::unique_ptr<unsigned char[]>>& buffers_now() {
  if (buffers.launch != emu::launch_count()) {
    buffers.list.clear();
    buffers.launch = emu::launch_count();
  }
  return buffers.list;
}

cudaError_t fail(cudaError_t e) { return emu::launching() ? emu::rt::device_error(e) : e; }

}  // namespace

extern "C" cudaError_t CUDARTAPI cuda_emu_device_error(int take) {
  if (!emu::launching()) return cudaSuccess;
  return emu::rt::device_last_error(take != 0);
}

extern "C" void* CUDARTAPI cudaGetParameterBuffer(size_t alignment, size_t size) {
  if (!emu::launching()) return nullptr;  // device code only
  const size_t align = alignment > 64 ? alignment : 64;  // a GB10 gives 64-byte aligned buffers
  auto& list = buffers_now();
  list.emplace_back(new unsigned char[size + align]());
  auto address = reinterpret_cast<uintptr_t>(list.back().get());
  return reinterpret_cast<void*>((address + align - 1) / align * align);
}

extern "C" cudaError_t CUDARTAPI cudaLaunchDevice(void* func, void* parameterBuffer, dim3 grid, dim3 block, unsigned int sharedMemSize,
                                                  cudaStream_t stream) {
  (void)sharedMemSize;
  if (!emu::launching()) return cudaErrorNotSupported;  // device code only
  if (!func || !parameterBuffer) return fail(cudaErrorInvalidValue);
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z || emu::too_large(block)) return fail(cudaErrorInvalidConfiguration);
  if (stream) return fail(cudaErrorInvalidValue);  // a GB10 refuses the tail-launch and fire-and-forget streams outside a device graph too
  static bool told = false;
  if (!told) {
    told = true;
    fprintf(stderr, "cuda-emulator: cudaLaunchDevice: a child grid cannot run while its parent grid runs (cudaErrorNotSupported)\n");
  }
  return fail(cudaErrorNotSupported);
}
