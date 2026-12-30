// SPDX-License-Identifier: Apache-2.0
/* The types of the kernels of a program, by their addresses, for calls that have only `void*`: kernel nodes of graphs, launches that a stream records, and cudaLaunchKernel(). tools/launch_syntax.py
 * puts a Known<> into each `__global__` function, so a kernel is known as soon as something names it. Outside API 1. */
#ifndef CUDA_EMU_KERNEL_TYPES_H
#define CUDA_EMU_KERNEL_TYPES_H
#include <stddef.h>
#include <string.h>

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "cuda_emu.h"
#include "cuda_runtime.h"
#include "device_names.h"
#include "runtime_state.h"

extern "C" [[gnu::weak]] void* cuda_emu_names_launch_memory(size_t* bytes);
extern "C" void* cuda_emu_launch_memory_here(size_t* bytes);

#pragma push_macro("gridDim")
#pragma push_macro("blockDim")
#undef gridDim
#undef blockDim
namespace emu::kernels {
struct Type {
  std::vector<size_t> sizes, aligns;  // of its parameters
  void (*call)(const void* kernel, void* const* arguments);
};
struct Types {
  std::mutex mutex;
  std::map<const void*, Type> of;
};
/* A function, as a kernel can be added before the variables of this header have their values: the order between a variable of a template and the others is open */
inline Types& types() {
  static Types all;
  return all;
}

template <class... P, size_t... I>
void call_with(void (*kernel)(P...), void* const* a, std::index_sequence<I...>) { kernel(P(*static_cast<std::remove_reference_t<P>*>(a[I]))...); }  // each thread has a copy
template <class... P>
bool add(void (*kernel)(P...)) {
  const std::lock_guard<std::mutex> lock(types().mutex);
  types().of.try_emplace(reinterpret_cast<const void*>(kernel),
                       Type{{sizeof(P)...}, {alignof(P)...}, [](const void* k, void* const* a) { call_with(reinterpret_cast<void (*)(P...)>(const_cast<void*>(k)), a, std::index_sequence_for<P...>{}); }});
  return true;
}
/* What stands in each kernel: `named` gives its address for the types of its parameters. The kernel is added when the program starts, as this names the variable, and not when the kernel runs. */
template <class T> struct Bare { using type = T; };
template <class T> struct Bare<T* __restrict__> { using type = T*; };
template <class Named, class... P>
struct Known {
  static bool look() {
    if constexpr (std::is_invocable_v<Named, void (*)(P...)>) {
      alignas(Named) static const char empty[sizeof(Named)] = {};  // a lambda without captures: nothing of it is read
      return add(reinterpret_cast<const Named&>(empty)(static_cast<void (*)(P...)>(nullptr)));
    }
    return false;
  }
  static inline const bool there = look();
};
template <class... P, class Named>
void known(Named) { (void)&Known<Named, typename Bare<P>::type...>::there; }
inline const Type* find(const void* kernel) {
  const std::lock_guard<std::mutex> lock(types().mutex);
  const auto at = types().of.find(kernel);
  return at == types().of.end() ? nullptr : &at->second;
}

inline bool fits(dim3 grid, dim3 block) {
  return grid.x && grid.y && grid.z && grid.x <= 0x7FFFFFFFu && grid.y <= 65535 && grid.z <= 65535 && block.x && block.y && block.z && block.x <= 1024 && block.y <= 1024 && block.z <= 64 &&
         block.x * block.y * block.z <= 1024;
}
/* A grid of the host, with the shared memory of its launch */
inline void start(dim3 grid, dim3 block, size_t bytes, std::function<void()> body) {
  if (!cuda_emu_names_launch_memory) {
    size_t capacity;
    void* const memory = cuda_emu_launch_memory_here(&capacity);
    shared_region(memory, capacity);
  }
  run_grid(grid, block, bytes, std::move(body));
}

/* The arguments of a node: their bytes, and pointers to them */
struct Kept {
  std::vector<max_align_t> bytes;
  std::vector<void*> at;
};
inline cudaError_t check(const cudaKernelNodeParams& p) {
  const Type* const type = find(p.func);
  if (!type || !fits(p.gridDim, p.blockDim) || p.sharedMemBytes > size_t(occupancy::most_shared(p.func))) return cudaErrorInvalidValue;
  if (p.extra) return cudaErrorNotSupported;  // arguments in one block of memory
  return type->sizes.empty() || p.kernelParams ? cudaSuccess : cudaErrorInvalidValue;
}
inline void* keep(cudaKernelNodeParams* p) {
  const Type& type = *find(p->func);
  constexpr size_t unit = sizeof(max_align_t);
  size_t units = 0;
  for (size_t n : type.sizes) units += (n + 2 * unit - 1) / unit;
  auto kept = std::make_unique<Kept>();
  kept->bytes.resize(units), units = 0;
  for (size_t i = 0; i < type.sizes.size(); i++) {
    kept->at.push_back(&kept->bytes[units]);
    memcpy(kept->at[i], p->kernelParams[i], type.sizes[i]);
    units += (type.sizes[i] + 2 * unit - 1) / unit;
  }
  p->kernelParams = kept->at.data();
  return kept.release();
}
inline cudaError_t run(const cudaKernelNodeParams& p, const rt::LaunchWith& with) {
  const Type& type = *find(p.func);
  rt::run_blocks(p.gridDim, p.blockDim, p.sharedMemBytes, with, non_portable_clusters(p.func), [call = type.call, kernel = p.func, a = p.kernelParams, graph = rt::graph_run] {
    rt::graph_run = graph;
    call(kernel, a);
  });
  return cudaSuccess;
}
inline int active(const cudaKernelNodeParams& p) { return occupancy::active(p.func, int(p.blockDim.x * p.blockDim.y * p.blockDim.z), p.sharedMemBytes); }
inline bool declared(const void* function, dim3* cluster) { return declared_cluster_dims(function, *cluster); }
/* At the places that nvcc gives to the parameters */
inline bool write(const cudaKernelNodeParams& p, size_t offset, const void* value, size_t bytes) {
  const Type& type = *find(p.func);
  size_t at = 0;
  for (size_t i = 0; i < type.sizes.size(); i++) {
    at = (at + type.aligns[i] - 1) / type.aligns[i] * type.aligns[i];
    const size_t from = offset > at ? offset : at, to = offset + bytes < at + type.sizes[i] ? offset + bytes : at + type.sizes[i];
    if (value && from < to) memcpy(static_cast<char*>(p.kernelParams[i]) + (from - at), static_cast<const char*>(value) + (from - offset), to - from);
    at += type.sizes[i];
  }
  return offset <= at && bytes <= at - offset;
}
inline const rt::KernelTypes hooks{[](const void* k) { return find(k) != nullptr; }, check, keep, [](void* p) { delete static_cast<Kept*>(p); }, run, write, active, declared};
inline const bool connected = (rt::kernel_types = &hooks, true);
}  // namespace emu::kernels
#pragma pop_macro("blockDim")
#pragma pop_macro("gridDim")

/* The last value counts, as on a GB10. There a handle that no conditional node of the running graph has is a fault (700). */
extern "C" inline void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value) {
  if (!emu::rt::set_condition(handle, value)) emu::stop("cudaGraphSetConditional: the graph that runs has no conditional node with this handle, or no graph runs");
}
/* The functions for graphs that CUDA has for kernels alone. cudaGraphLaunch() has the host's name: the runtime looks whether a kernel calls it. */
#ifndef cudaStreamGraphTailLaunch
#define cudaStreamGraphTailLaunch ((cudaStream_t)0x0100000000000000)
#define cudaStreamGraphFireAndForget ((cudaStream_t)0x0200000000000000)
#define cudaStreamGraphFireAndForgetAsSibling ((cudaStream_t)0x0300000000000000)
#endif
inline cudaGraphExec_t cudaGetCurrentGraphExec() { return emu::rt::running_graph(); }
inline cudaError_t cudaGraphKernelNodeUpdatesApply(const cudaGraphKernelNodeUpdate* updates, size_t count) { return emu::rt::update_nodes(updates, count); }
inline cudaError_t cudaGraphKernelNodeSetParam(cudaGraphDeviceNode_t node, size_t offset, const void* value, size_t size) {
  cudaGraphKernelNodeUpdate u{node, cudaGraphKernelNodeFieldParam, {dim3()}};
  u.updateData.param.pValue = value, u.updateData.param.offset = offset, u.updateData.param.size = size;
  return emu::rt::update_nodes(&u, 1);
}
inline cudaError_t cudaGraphKernelNodeSetEnabled(cudaGraphDeviceNode_t node, bool enable) {
  cudaGraphKernelNodeUpdate u{node, cudaGraphKernelNodeFieldEnabled, {dim3()}};
  u.updateData.isEnabled = enable;
  return emu::rt::update_nodes(&u, 1);
}
inline cudaError_t cudaGraphKernelNodeSetGridDim(cudaGraphDeviceNode_t node, dim3 grid) {
  const cudaGraphKernelNodeUpdate u{node, cudaGraphKernelNodeFieldGridDim, {grid}};
  return emu::rt::update_nodes(&u, 1);
}
#endif
