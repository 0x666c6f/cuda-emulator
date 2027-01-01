// SPDX-License-Identifier: Apache-2.0
// The kernels of PTX modules that tools/ptx_module.py has made C++ of, for cuModuleLoadData() and cuLaunchKernel(). docs/PTX_MODULES.md. Outside API 1.
#ifndef CUDA_EMU_PTX_MODULES_H
#define CUDA_EMU_PTX_MODULES_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#pragma push_macro("__noinline__")
#undef __noinline__  // CUDA's name, and the C++ library's
#include <string>
#include <vector>
#pragma pop_macro("__noinline__")

#include "cuda.h"

namespace emu::ptx_module {
using Function = void (*)(unsigned char* result, unsigned char* const* parameter);
struct Kernel {
  const char* name;
  Function run;
  uint32_t fixed;    // bytes of its own shared variables
  uint32_t dynamic;  // where the memory of the launch begins
  uint32_t bytes;    // of its parameters in one buffer, for a launch from inside a kernel
  const uint32_t* places;  // of each parameter there, and ~0 behind the last
  uint32_t cluster[3];  // the clusters that it declares, or 0
};
struct Global {
  const char* name;
  unsigned char** at;
};
/* One module. The text that it was made of is known by a hash of 64 bits. */
struct Image {
  uint64_t text;
  const Kernel* kernels;
  const Global* globals;
  void (*names)();  // writes the addresses that initial values of variables have
};
/* A word of a variable whose initial value is an address. The host may have written it before the first launch, and that stays. */
inline void initial(unsigned char* word, uint64_t address) {
  uint64_t now;
  memcpy(&now, word, 8);
  if (!now) memcpy(word, &address, 8);
}
void add(const Image* image);
struct Added {
  explicit Added(const Image* image) { add(image); }
};
/* What %envreg1 and %envreg2 point to in a cooperative launch, and null in another: cooperative_groups counts the arrivals of blocks in it */
struct Workspace {
  uint32_t size = 16, barrier = 0, rest[2] = {};
};
extern thread_local Workspace* workspace;
/* A launch without clusters and with the host's addresses for shared memory: then a number that lies in the block's memory is that place */
extern thread_local bool plain_shared;
/* %globaltimer in nanoseconds, with the time that lanes slept. It sleeps first if it gets a time. */
uint64_t global_time(uint32_t sleep = 0);
/* The functions that every device has */
void system_vprintf(unsigned char* result, unsigned char* const* parameter);
void system_malloc(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphSetConditional(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphLaunch(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphKernelNodeUpdatesApply(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphKernelNodeSetParam(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphKernelNodeSetEnabled(unsigned char* result, unsigned char* const* parameter);
void system_cudaGraphKernelNodeSetGridDim(unsigned char* result, unsigned char* const* parameter);
uint64_t current_graph();
void system_free(unsigned char* result, unsigned char* const* parameter);
[[noreturn]] void system_assertfail(unsigned char* result, unsigned char* const* parameter);
/* Launches from inside a kernel, and what else CUDA has there */
void system_cudaCDP2GetParameterBufferV2(unsigned char* result, unsigned char* const* parameter);
void system_cudaCDP2LaunchDeviceV2(unsigned char* result, unsigned char* const* parameter);
/* The others by their names behind __cudaCDP2, and what answers */
#define CUDA_EMU_DEVICE_FUNCTIONS(X) \
  X(MemcpyAsync, rt::device_copy) X(Memcpy2DAsync, cudaMemcpy2DAsync) X(Memcpy3DAsync, cudaMemcpy3DAsync) X(MemsetAsync, cudaMemsetAsync) X(Memset2DAsync, cudaMemset2DAsync) \
  X(Memset3DAsync, cudaMemset3DAsync) X(StreamCreateWithFlags, cudaStreamCreateWithFlags) X(StreamDestroy, cudaStreamDestroy) X(StreamWaitEvent, cudaStreamWaitEvent) \
  X(EventCreateWithFlags, cudaEventCreateWithFlags) X(EventRecord, cudaEventRecord) X(EventDestroy, cudaEventDestroy) X(GetLastError, cudaGetLastError) X(PeekAtLastError, \
  cudaPeekAtLastError) X(GetErrorString, cudaGetErrorString) X(GetErrorName, cudaGetErrorName) X(GetDevice, cudaGetDevice) X(GetDeviceCount, cudaGetDeviceCount) X(RuntimeGetVersion, \
  cudaRuntimeGetVersion) X(DeviceGetAttribute, cudaDeviceGetAttribute) X(DeviceGetLimit, cudaDeviceGetLimit) X(DeviceGetCacheConfig, cudaDeviceGetCacheConfig) X(DeviceGetSharedMemConfig, \
  cudaDeviceGetSharedMemConfig) X(Malloc, rt::device_malloc) X(Free, cudaFree) X(FuncGetAttributes, attributes_of) X(OccupancyMaxActiveBlocksPerMultiprocessor, blocks_of_any) \
  X(OccupancyMaxActiveBlocksPerMultiprocessorWithFlags, blocks_of)
#define CUDA_EMU_DECLARE(name, function) void system_cudaCDP2##name(unsigned char* result, unsigned char* const* parameter);
CUDA_EMU_DEVICE_FUNCTIONS(CUDA_EMU_DECLARE)
#undef CUDA_EMU_DECLARE
}  // namespace emu::ptx_module

namespace emu::rt {
/* What the text of a PTX module says about its kernels and variables. False if it is no such text. */
struct PtxKernel {
  std::string name;
  std::vector<size_t> sizes, offsets;  // of its parameters
};
struct PtxVariable {
  std::string name;
  std::vector<unsigned char> bytes;  // what it begins with
};
bool read_ptx(const char* text, std::vector<PtxKernel>& kernels, std::vector<PtxVariable>& variables);

struct ModuleLaunch {
  const void* module;  // which one: two loads of one text have their own variables
  const char* text;
  const char* kernel;
  unsigned grid[3], block[3], shared;
  void* const* parameters;
  void* (*global)(const void* module, const char* name);  // the address of a variable of the module, or null
  bool cooperative = false, non_portable = false;
  unsigned cluster[3] = {0, 0, 0};  // blocks, or 0 without a cluster dimension
  unsigned preferred[3] = {0, 0, 0};
};
/* Runs a kernel of a module. CUDA_ERROR_NOT_SUPPORTED if there is no C++ of it and no way to make it. */
CUresult run_module(const ModuleLaunch& launch);
/* The bytes of the shared variables that a kernel of a module has itself, or -1 if there is no C++ of the module */
long shared_of_module(const ModuleLaunch& launch);
bool cluster_of_module(const ModuleLaunch& launch, unsigned cluster[3]);  // whether the kernel declares the dimensions of its clusters
}  // namespace emu::rt
#endif
