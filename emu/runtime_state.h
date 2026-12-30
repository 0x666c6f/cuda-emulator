/* runtime_state.h — internal runtime/driver state interface shared with Lane 13
 * (Emu Runtime Launch & Devices) and the emulator scheduler.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Intentionally includes only C headers and driver_types.h so it compiles safely
 * behind CUDA_EMU_NOINLINE and does not inject kernel race-check marks.
 */
#ifndef CUDA_EMU_RUNTIME_STATE_H
#define CUDA_EMU_RUNTIME_STATE_H

#include <stddef.h>
#include <stdint.h>

#include "driver_types.h"

#ifdef __cplusplus
namespace emu {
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

/* What kernel_types.h knows about the kernels of a program, for the kernel nodes of graphs. Null in a program without it: such a node is then kept as it is and does not run.
 * known: that it is a kernel. check: what CUDA says about a launch with these. keep: takes a copy of the arguments, and kernelParams then points there. drop: gives it back. run: the grid. */
struct KernelTypes {
  bool (*known)(const void* function);
  cudaError_t (*check)(const cudaKernelNodeParams& node);
  void* (*keep)(cudaKernelNodeParams* node);
  void (*drop)(void* kept);
  void (*run)(const cudaKernelNodeParams& node);
};
extern const KernelTypes* kernel_types;
/* The memory and the size of a variable that an object of nvcc has registered, by its address for the host: 1, or 0 if this is no such variable, and -1 if it can be no other either. Null in a program without such objects. */
extern int (*symbol_of)(const void* host, void** place, size_t* size);
/* A launch into a stream. If the stream records a graph this makes a node of it, and *recorded is true. */
cudaError_t record_kernel(cudaStream_t stream, const cudaKernelNodeParams& node, bool* recorded);

/* Resets all runtime/driver state (allocations, streams, events, contexts, errors). Test helper only. */
void reset_all_for_test();

}  // namespace rt
}  // namespace emu
#endif

#endif /* CUDA_EMU_RUNTIME_STATE_H */
