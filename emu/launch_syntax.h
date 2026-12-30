// SPDX-License-Identifier: Apache-2.0
/* What tools/launch_syntax.py makes of `kernel<<<grid, block, bytes, stream>>>(arguments)`. As with nvcc the configuration comes first and then the arguments, also those of a launch that
 * fails. They are evaluated once, become what the kernel's parameters are, and each thread has a copy. Outside API 1. */
#ifndef CUDA_EMU_LAUNCH_SYNTAX_H
#define CUDA_EMU_LAUNCH_SYNTAX_H
#include <functional>
#include <new>
#include <string.h>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cuda_emu.h"
#include "cuda_runtime.h"
#include "device_launch.h"
#include "device_names.h"
#include "kernel_types.h"
#include "runtime_state.h"

/* A kernel has the linkage that its declaration gives it, so `static __global__` and `extern "C" __global__` compile too. */
#undef __global__
#define __global__ cuda_emu_kernel_here  // the tool takes it out, and gives the kernel its place in kernel_types.h

using cuda_emu_launch_syntax_here = int;  // tools/launch_syntax.py looks for it

namespace emu {
struct TileBody {  // in this namespace, where cuda_tile.h has run_tiles(), if the source includes it
  std::function<void()> body;
  void operator()() const { body(); }
};
}  // namespace emu

namespace emu::syntax {
struct Config {
  dim3 grid, block;
  size_t bytes;
  cudaStream_t stream;
  bool tiles;
  Config(dim3 grid, dim3 block, size_t bytes = 0, cudaStream_t stream = nullptr) : grid(grid), block(block), bytes(bytes), stream(stream), tiles(false) {}
  Config(dim3 grid) : grid(grid), block(0, 0, 0), bytes(0), stream(nullptr), tiles(true) {}  // a grid alone launches a kernel of tiles
  bool fits() const { return kernels::fits(grid, block); }
};

template <class... P>
struct Parameters {};
/* The parameters of a kernel that is one function. An overload or a template that takes its types from the arguments is none, and this is then not there. */
template <class... P, class X>
Parameters<P...> parameters(void (*)(P...), X);

template <class T>
struct alignas(T) Bytes {  // a parameter reaches the device byte by byte
  unsigned char at[sizeof(T)];
  explicit Bytes(const T& v) { memcpy(at, static_cast<const void*>(&v), sizeof v); }
};

template <class B>
auto tiles(dim3 grid, B body, int) -> decltype(run_tiles(grid, body)) { run_tiles(grid, std::move(body)); }
template <class B>
void tiles(dim3, B, long) { stop("a launch with a grid alone is for kernels of tiles: include cuda_tile.h"); }

inline bool records(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}
template <class Tiles>  // known where the launch stands
void run(const Config& how, const void* kernel, void** arguments, std::function<void()> body) {
  if (B.cur) {
    if (how.tiles) stop("a launch of tiles from inside a kernel");
    device_launch(how.grid, how.block, how.bytes, how.stream, std::move(body));  // it starts when this grid is over
    return;
  }
  if (rt::in_host_callback()) return void(rt::record_error(cudaErrorNotPermitted));
  if (!how.tiles && rt::ensure_initialized() == cudaSuccess) {
    bool recorded = false;
    rt::LaunchAttributes attributes;
    if (!kernel && records(how.stream)) stop("a launch into a stream that records a graph: write the types of the kernel in the launch");
    if (kernel)
      if (const cudaError_t error = rt::record_kernel(how.stream, {const_cast<void*>(kernel), how.grid, how.block, unsigned(std::min(how.bytes, size_t(UINT32_MAX))), arguments, nullptr}, &recorded, attributes); error || recorded)
        return void(rt::record_error(error));
  }
  if (how.tiles) return tiles(how.grid, Tiles{std::move(body)}, 0);
  const int may = kernel ? how.bytes <= size_t(occupancy::most_shared(kernel)) : occupancy::may_have(how.bytes);
  if (may < 0) stop("cudaFuncSetAttribute has given a kernel another limit of shared memory, and this launch does not say if it is that one: write the types of the kernel in the launch");
  if (!how.fits() || !may) return void(rt::record_error(cudaErrorInvalidValue));
  if (how.stream && how.stream != cudaStreamLegacy && how.stream != cudaStreamPerThread)
    if (const cudaError_t error = rt::validate_stream(how.stream); error != cudaSuccess) return void(rt::record_error(error));
  rt::LaunchWith with;
  if (kernel && declared_cluster_dims(kernel, with.cluster)) {
    with.clusters = true;
    if (how.grid.x % with.cluster.x || how.grid.y % with.cluster.y || how.grid.z % with.cluster.z) return void(rt::record_error(cudaErrorInvalidClusterSize));
  }
  if (!with.clusters) return kernels::start(how.grid, how.block, how.bytes, std::move(body));
  rt::run_blocks(how.grid, how.block, how.bytes, with, non_portable_clusters(kernel), std::move(body));
}

/* The address of the kernel by which cudaFuncSetAttribute knows it, if the types of its parameters are these */
template <class... P, class Named>
const void* address(const Named& named) {
  if constexpr (std::is_invocable_v<Named, void (*)(P...)>) {
    const auto kernel = named(static_cast<void (*)(P...)>(nullptr));
    kernels::add(kernel);
    return reinterpret_cast<const void*>(kernel);
  }
  else return nullptr;
}
template <class Body, class... P>
void start(const Config& how, const void* kernel, const Body& body, P&... given) {
  std::tuple<Bytes<P>...> held{Bytes<P>(given)...};
  void* arguments[] = {const_cast<void*>(static_cast<const volatile void*>(std::addressof(given)))..., nullptr};
  run<TileBody>(how, kernel, arguments, [body, held] {
    auto mine = held;
    std::apply([&](auto&... v) { body(std::move(*std::launder(reinterpret_cast<P*>(v.at)))...); }, mine);
  });
}
template <class Named, class Body>
struct Deduced {
  Config how;
  Named named;
  Body body;
  template <class... A>
  void operator()(A... given) const { start(how, address<A...>(named), body, given...); }
};
template <class Named, class Body, class... P>
struct Typed {
  Config how;
  Named named;
  Body body;
  void operator()(P... given) const { start<Body, std::remove_const_t<P>...>(how, address<P...>(named), body, const_cast<std::remove_const_t<P>&>(given)...); }
  template <class... A, std::enable_if_t<sizeof...(A) != sizeof...(P), int> = 0>
  void operator()(A... given) const { start(how, address<P...>(named), body, given...); }  // the others have defaults, or this is a template that takes a pack
};
template <class Named, class Body, class... P>
Typed<Named, Body, P...> typed(const Config& how, Named named, Body body, Parameters<P...>) { return {how, std::move(named), std::move(body)}; }

template <class Kernel, class Named, class Body>
auto bind(const Config& how, Kernel, Named named, Body body) {
  if constexpr (std::is_invocable_v<Kernel, int>) return typed(how, std::move(named), std::move(body), std::invoke_result_t<Kernel, int>{});
  else return Deduced<Named, Body>{how, std::move(named), std::move(body)};
}
}  // namespace emu::syntax

/* The templates of cuda_runtime.h in front of the functions that take addresses */
extern "C" {
cudaError_t cudaLaunchCooperativeKernel(const void* kernel, dim3 grid, dim3 block, void** arguments, size_t bytes, cudaStream_t stream);
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* kernel, void** arguments);
}
template <class T>
inline cudaError_t cudaLaunchCooperativeKernel(T* kernel, dim3 grid, dim3 block, void** arguments, size_t bytes = 0, cudaStream_t stream = nullptr) {
  return ::cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), grid, block, arguments, bytes, stream);
}
#ifndef CUDA_EMU_LAUNCH_EX_H  // it has one that stops where this one gives back the error
template <class... P, class... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(P...), A&&... arguments) {
  return [&](P... given) {
    void* all[] = {const_cast<void*>(static_cast<const volatile void*>(std::addressof(given)))..., nullptr};
    return ::cudaLaunchKernelExC(config, reinterpret_cast<const void*>(kernel), all);
  }(std::forward<A>(arguments)...);
}
template <class... A>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, const cudaKernel_t kernel, A&&... arguments) {
  void* all[] = {const_cast<void*>(static_cast<const volatile void*>(std::addressof(arguments)))..., nullptr};
  return ::cudaLaunchKernelExC(config, reinterpret_cast<const void*>(kernel), all);
}
#endif
#endif
