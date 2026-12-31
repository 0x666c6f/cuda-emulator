// SPDX-License-Identifier: Apache-2.0
// In front of the file of this name in libcu++, where cuda::launch gives a kernel to the driver as a CUfunction. Behind cccl.h the grid runs on the emulator, with the configuration, the options
// and the checks of the other files of libcu++. Without it this is libcu++'s own file.
#ifndef CUDA_EMU_LAUNCH_H
#define CUDA_EMU_LAUNCH_H

#ifndef CUDA_EMU_CCCL
#include_next <cuda/__launch/launch.h>
#else
#include_next <cuda/__launch/configuration.h>  // these name files of libcu++, whose folder comes later
#include_next <cuda/__runtime/ensure_current_context.h>
#include_next <cuda/__stream/launch_transform.h>
#include_next <cuda/__stream/stream_ref.h>

#include "cluster.h"

extern "C" void* cuda_emu_launch_memory_here(size_t* bytes);
extern "C" [[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);  // there if a kernel names the memory of its launch

#include_next <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <class S>
_CCCL_CONCEPT work_submitter = ::cuda::std::is_convertible_v<S, ::cuda::stream_ref>;

namespace __emu {
struct none {};  // a submitter that is no stream has none to give to launch_transform
/* This host thread has the memory of a block, also for a kernel that asks for it and never names it. */
inline void shared_memory() {
  if (::cuda_emu_names_launch_memory) return;
  size_t bytes;
  void* const memory = ::cuda_emu_launch_memory_here(&bytes);
  ::emu::shared_region(memory, bytes);
}
/* `body` runs for each thread. `kernel` stands for the kernel with the driver: libcu++ asks for its shared memory and sets the most that it may have. */
template <class Config, class Body>
void launch(::cuda::stream_ref stream, const Config& conf, const void* kernel, Body body) {
  static_assert(!::cuda::std::is_same_v<decltype(conf.hierarchy()), no_init_t>, "Can't launch a configuration without hierarchy dimensions");
  constexpr bool clusters = Config::hierarchy_type::has_level(cluster);
  ::CUlaunchAttribute attributes[__detail::kernel_config_count_attr_space(conf) + 1];
  ::CUlaunchConfig config{};
  config.attrs = attributes;
  if (const ::cudaError_t error = __detail::apply_kernel_config(conf, config, reinterpret_cast<::CUfunction>(const_cast<void*>(kernel))))
    _CCCL_THROW(::cuda::cuda_error, error, "Failed to prepare a launch configuration");
  const auto to_dim3 = [](auto d) { return dim3(unsigned(d.x), unsigned(d.y), unsigned(d.z)); };
  const dim3 grid_of_blocks = to_dim3(block.dims(grid, conf)), threads = to_dim3(gpu_thread.dims(block, conf));
  dim3 group(0, 0, 0);
  if constexpr (clusters) group = to_dim3(block.dims(cluster, conf));
  bool cooperative = false;
  for (unsigned i = 0; i < config.numAttrs; ++i) {
    if (attributes[i].id == ::CU_LAUNCH_ATTRIBUTE_COOPERATIVE) cooperative = attributes[i].value.cooperative;
    else if (attributes[i].id != ::CU_LAUNCH_ATTRIBUTE_PRIORITY) ::emu::stop("cuda::launch with an option that the emulator does not have");
  }
  if (const auto error = ::cuStreamQuery(stream.get()); error != ::CUDA_SUCCESS && error != ::CUDA_ERROR_NOT_READY) _CCCL_THROW(::cuda::cuda_error, static_cast<::cudaError_t>(error), "Failed to launch a kernel");
  const bool empty = !(grid_of_blocks.x && grid_of_blocks.y && grid_of_blocks.z && threads.x && threads.y && threads.z);
  const bool large = threads.x > 1024 || threads.y > 1024 || threads.z > 64 || uint64_t(threads.x) * threads.y * threads.z > 1024 || grid_of_blocks.x > 0x7FFFFFFFu || grid_of_blocks.y > 65535 || grid_of_blocks.z > 65535;
  if (empty || large || config.sharedMemBytes > unsigned(::emu::occupancy::most_shared(kernel)))
    _CCCL_THROW(::cuda::cuda_error, ::cudaErrorInvalidValue, "Failed to launch a kernel");
  if (cooperative && clusters) ::emu::stop("a cooperative launch with clusters");
  /* Blocks that wait for each other have to be there at once. */
  const uint64_t blocks = cooperative ? uint64_t(grid_of_blocks.x) * grid_of_blocks.y * grid_of_blocks.z : clusters ? uint64_t(group.x) * group.y * group.z : 1;
  if (blocks > 256) ::emu::stop("a cooperative launch of more than 256 blocks");
  if (blocks > 1) ::emu::blocks_together(uint32_t(blocks), shared_memory, 1u << 24);
  shared_memory();
  if (cooperative) ::emu::run_cooperative_grid(grid_of_blocks, threads, config.sharedMemBytes, body);
  else if (clusters) ::emu::run_grid(grid_of_blocks, threads, group, config.sharedMemBytes, body);
  else ::emu::run_grid(grid_of_blocks, threads, config.sharedMemBytes, body);
  if (blocks > 1) ::emu::blocks_together(1);
}
template <class Kernel> inline constexpr char identity = 0;  // its address, for a kernel that is a functor
}  // namespace __emu

/* A functor whose operator() is the kernel, with the configuration as its first argument if it takes one. */
_CCCL_TEMPLATE(class... Args, class... Options, class S, class Dimensions, class Kernel)
_CCCL_REQUIRES(work_submitter<S> _CCCL_AND(!::cuda::std::is_pointer_v<Kernel>) _CCCL_AND(!::cuda::std::is_function_v<Kernel>))
_CCCL_HOST_API void launch(S&& submitter, const kernel_config<Dimensions, Options...>& conf, const Kernel& kernel, Args&&... args) {
  __ensure_current_context context{submitter};
  const ::cuda::stream_ref stream = submitter;
  const auto combined = conf.combine_with_default(kernel);
  [&](::cuda::std::decay_t<transformed_device_argument_t<Args>>... given) {
    __emu::launch(stream, combined, &__emu::identity<Kernel>, [&] {
      Kernel mine = kernel;  // each thread has parameters of its own
      [&](auto... values) {
        if constexpr (::cuda::std::is_invocable_v<Kernel&, decltype(combined), decltype(values)&...>) mine(combined, values...);
        else mine(values...);
      }(given...);
    });
  }(launch_transform(stream, ::cuda::std::forward<Args>(args))...);
}

/* A __global__ function, with the configuration as its first parameter or without it. */
_CCCL_TEMPLATE(class... Params, class... Args, class S, class... Options, class Dimensions)
_CCCL_REQUIRES(work_submitter<S> _CCCL_AND(sizeof...(Params) == sizeof...(Args)))
_CCCL_HOST_API void launch(S&& submitter, const kernel_config<Dimensions, Options...>& conf, void (*kernel)(kernel_config<Dimensions, Options...>, Params...), Args&&... args) {
  __ensure_current_context context{submitter};
  const ::cuda::stream_ref stream = submitter;
  [&](Params... given) { __emu::launch(stream, conf, reinterpret_cast<const void*>(kernel), [&] { kernel(conf, given...); }); }(launch_transform(stream, ::cuda::std::forward<Args>(args))...);
}
_CCCL_TEMPLATE(class... Params, class... Args, class S, class... Options, class Dimensions)
_CCCL_REQUIRES(work_submitter<S> _CCCL_AND(sizeof...(Params) == sizeof...(Args)))
_CCCL_HOST_API void launch(S&& submitter, const kernel_config<Dimensions, Options...>& conf, void (*kernel)(Params...), Args&&... args) {
  __ensure_current_context context{submitter};
  const ::cuda::stream_ref stream = submitter;
  [&](Params... given) { __emu::launch(stream, conf, reinterpret_cast<const void*>(kernel), [&] { kernel(given...); }); }(launch_transform(stream, ::cuda::std::forward<Args>(args))...);
}

_CCCL_END_NAMESPACE_CUDA

#include_next <cuda/std/__cccl/epilogue.h>
#endif
#endif
