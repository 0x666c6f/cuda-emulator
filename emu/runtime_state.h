/* runtime_state.h — internal runtime/driver state interface shared with Lane 13
 * (Emu Runtime Launch & Devices) and the emulator scheduler.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * It compiles behind CUDA_EMU_NOINLINE, and does not inject kernel race-check marks.
 */
#ifndef CUDA_EMU_RUNTIME_STATE_H
#define CUDA_EMU_RUNTIME_STATE_H

#include <stddef.h>
#include <stdint.h>

#pragma push_macro("__noinline__")
#undef __noinline__
#include <functional>
#include <map>
#pragma pop_macro("__noinline__")

#include "driver_types.h"

#ifdef __cplusplus
namespace emu {
bool inside_kernel();  // cuda_emu.cpp
namespace rt {

/* Thread-local Runtime API last-error slot.
 * Lane 6 records failures from runtime API calls via record_error();
 * Lane 13 implements cudaGetLastError() -> take_last_error() and
 * cudaPeekAtLastError() -> peek_last_error(). */
cudaError_t record_error(cudaError_t err);
cudaError_t peek_last_error();
cudaError_t take_last_error();
void set_last_error(cudaError_t err);

/* Ensures the emulated GB10 device and primary context are initialized on the calling thread. */
cudaError_t ensure_initialized();
int current_device();

/* Validates a stream handle (0, cudaStreamLegacy, cudaStreamPerThread, or a live created stream).
 * Returns cudaSuccess or cudaErrorInvalidResourceHandle. */
cudaError_t validate_stream(cudaStream_t stream);

/* Shared GB10 hardware identity and CUdevice_attribute table (measured on NVIDIA GB10).
 * Lane 13's cudaDeviceGetAttribute / cudaGetDeviceProperties can query this directly. */
cudaError_t device_attribute(int device, int attr, int* value);
const char* device_name(int device);
size_t device_total_mem(int device);
const char* device_pci_bus_id(int device);

/* True while the calling host thread is executing a cudaLaunchHostFunc / cudaStreamAddCallback. */
bool in_host_callback();

/* What the attributes of a launch or a node change about the blocks: whether all of them are there at once, and the dimensions of the clusters */
struct LaunchWith {
  bool cooperative = false, clusters = false;
  dim3 cluster{0, 0, 0}, preferred{0, 0, 0};  // the larger clusters that a device may take instead
};
using LaunchAttributes = std::map<int, cudaLaunchAttributeValue>;  // by cudaLaunchAttributeID

/* What kernel_types.h knows about the kernels of a program, for the kernel nodes of graphs. Null in a program without it: such a node is then kept as it is and does not run.
 * known: that it is a kernel. check: what CUDA says about a launch with these. keep: takes a copy of the arguments, and kernelParams then points there. drop: gives it back. run: the grid.
 * active: how many blocks of it one processor has at once. declared: whether it has __cluster_dims__, and which. */
struct KernelTypes {
  bool (*known)(const void* function);
  cudaError_t (*check)(const cudaKernelNodeParams& node);
  void* (*keep)(cudaKernelNodeParams* node);
  void (*drop)(void* kept);
  cudaError_t (*run)(const cudaKernelNodeParams& node, const LaunchWith& with);
  /* Bytes of the arguments that keep() has copied, at their places in the kernel's block of parameters. False: they lie outside. Without a value it only looks. */
  bool (*write)(const cudaKernelNodeParams& node, size_t offset, const void* value, size_t bytes);
  int (*active)(const cudaKernelNodeParams& node);
  bool (*declared)(const void* function, dim3* cluster);
};
extern const KernelTypes* kernel_types;
/* The memory and the size of a variable that an object of nvcc has registered, by its address for the host: 1, or 0 if this is no such variable, and -1 if it can be no other either. Null in a program without such objects. */
extern int (*symbol_of)(const void* host, void** place, size_t* size);
/* A launch into a stream. If the stream records a graph this makes a node of it, and *recorded is true. The attributes then have the handle of a node that kernels may change. */
cudaError_t record_kernel(cudaStream_t stream, const cudaKernelNodeParams& node, bool* recorded, LaunchAttributes& attributes);

/* launch_attributes.cpp. attribute_size: that of the value that a node gives back, false for one that it does not have. attribute_value: whether a node or a launch takes this value, which can become another.
 * settle: the clusters that a kernel declares, and all that CUDA refuses before a launch or a node with these runs. run_blocks: a grid with them. launch_kernel: a launch, at once or into a stream that records. */
bool attribute_size(int id, size_t* bytes);
cudaError_t attribute_value(int id, cudaLaunchAttributeValue* value, bool node);
LaunchWith launch_with(const LaunchAttributes& attributes);
cudaError_t settle(const cudaKernelNodeParams& node, LaunchWith* with);
cudaError_t settle_preferred(dim3 grid, const LaunchWith& with);
void run_blocks(dim3 grid, dim3 block, size_t bytes, const LaunchWith& with, bool non_portable, std::function<void()> body);
cudaError_t launch_kernel(const cudaKernelNodeParams& node, cudaStream_t stream, const cudaLaunchAttribute* attributes, unsigned count);
cudaError_t event_of_launch(cudaEvent_t event);  // whether a launch may record it

/* The graph that runs: the values of the handles of its conditional nodes, and the graphs that its kernels launch. Each host thread that runs blocks of a kernel of it has the pointer; null in other launches. */
struct GraphRun;
extern thread_local GraphRun* graph_run;
/* cudaGraphSetConditional() of a kernel. False: no graph runs here, or it has no conditional node with this handle. */
bool set_condition(cudaGraphConditionalHandle handle, unsigned int value);

/* In a kernel: %current_graph_exec, and changes of nodes that the graph's owner has made updatable for the device */
cudaGraphExec_t running_graph();
cudaError_t update_nodes(const cudaGraphKernelNodeUpdate* updates, size_t count);

/* The functions of the runtime that CUDA has for kernels too, for a call inside a kernel: device_runtime.cpp */
cudaError_t device_error(cudaError_t error);
cudaError_t device_last_error(bool take);
cudaError_t device_malloc(void** to, size_t bytes);
cudaError_t device_free(void* at);
cudaError_t device_copy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t device_copy_2d(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t device_copy_3d(const cudaMemcpy3DParms* p, cudaStream_t stream);
cudaError_t device_set(void* to, int value, size_t bytes, cudaStream_t stream);
cudaError_t device_set_3d(cudaPitchedPtr to, int value, cudaExtent size, cudaStream_t stream);
cudaError_t device_stream(cudaStream_t* to, unsigned flags);
cudaError_t device_stream_end(cudaStream_t stream);
cudaError_t device_event(cudaEvent_t* to, unsigned flags);
cudaError_t device_event_use(cudaEvent_t event, cudaStream_t stream, bool end = false);
bool device_limit(size_t* to, int limit, cudaError_t* said);  // false: ask the host's

/* Resets all runtime/driver state (allocations, streams, events, contexts, errors). Test helper only. */
void reset_all_for_test();

}  // namespace rt
}  // namespace emu
#endif

#endif /* CUDA_EMU_RUNTIME_STATE_H */
