// SPDX-License-Identifier: Apache-2.0
// In front of the file of this name in libcu++, which opens libcuda.so.1 and asks it for each driver function. Behind cccl.h it gets the emulator's instead, also on a machine that has a driver.
#ifndef CUDA_EMU_DRIVER_API_H
#define CUDA_EMU_DRIVER_API_H

#ifdef CUDA_EMU_CCCL
#include <dlfcn.h>
#include <string.h>
#include "cuda.h"
/* More of CUmemPool_attribute, which libcu++ asks about. */
constexpr CUmemPool_attribute CU_MEMPOOL_ATTR_EXPORT_HANDLE_TYPES = CUmemPool_attribute(0xA), CU_MEMPOOL_ATTR_LOCATION_ID = CUmemPool_attribute(0xB), CU_MEMPOOL_ATTR_LOCATION_TYPE = CUmemPool_attribute(0xC),
                              CU_MEMPOOL_ATTR_MAX_POOL_SIZE = CUmemPool_attribute(0xD), CU_MEMPOOL_ATTR_HW_DECOMPRESS_ENABLED = CUmemPool_attribute(0xE);
inline void* cuda_emu_open_driver(const char*, int) {
  static char library;
  return &library;
}
/* cuda::launch asks these three about its kernel, for which emu/include/cuda/__launch/launch.h gives an address. */
inline CUresult cuda_emu_load_kernel(CUfunction) { return CUDA_SUCCESS; }
inline CUresult cuda_emu_kernel_attribute(int* value, CUfunction_attribute what, CUfunction kernel) {
  if (what == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) *value = emu::occupancy::most_shared(kernel);
  else if (what == CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) *value = 0;  // only nvcc knows how much its `__shared__` variables take
  else emu::stop("cuda::launch: an attribute of a kernel that only nvcc knows");
  return CUDA_SUCCESS;
}
inline CUresult cuda_emu_set_kernel_attribute(CUfunction kernel, CUfunction_attribute what, int value) {
  if (what != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) emu::stop("cuda::launch: an attribute of a kernel that the emulator does not set");
  if (value < 0 || value > 101376) return CUDA_ERROR_INVALID_VALUE;
  emu::occupancy::most_shared(kernel, &value);
  return CUDA_SUCCESS;
}
/* On a GB10 these work without a current context, by the context of the stream, event or memory that they get. The emulator's ask for a current one, so it is current for the call. */
template <auto F>
struct cuda_emu_by_handle;
template <class... A, CUresult (*F)(A...)>
struct cuda_emu_by_handle<F> {
  static CUresult call(A... a) {
    CUcontext context = nullptr;
    unsigned flags;
    int active = 0;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context || cuDevicePrimaryCtxGetState(0, &flags, &active) != CUDA_SUCCESS || !active) return F(a...);
    cuDevicePrimaryCtxRetain(&context, 0);
    cuCtxPushCurrent(context);
    const CUresult result = F(a...);
    cuCtxPopCurrent(&context);
    cuDevicePrimaryCtxRelease(0);
    return result;
  }
};
inline void* cuda_emu_find_by_handle(const char* name, int version) {
  if (!strcmp(name, "cuStreamGetCtx") && version >= 12050) return reinterpret_cast<void*>(&cuda_emu_by_handle<&cuStreamGetCtx_v2>::call);
#define CUDA_EMU_BY_HANDLE(f) \
  if (!strcmp(name, #f)) return reinterpret_cast<void*>(&cuda_emu_by_handle<&f>::call);
  CUDA_EMU_BY_HANDLE(cuStreamGetCtx) CUDA_EMU_BY_HANDLE(cuStreamGetPriority) CUDA_EMU_BY_HANDLE(cuStreamGetId) CUDA_EMU_BY_HANDLE(cuStreamGetDevice) CUDA_EMU_BY_HANDLE(cuStreamQuery) CUDA_EMU_BY_HANDLE(cuStreamSynchronize)
  CUDA_EMU_BY_HANDLE(cuStreamWaitEvent) CUDA_EMU_BY_HANDLE(cuStreamAddCallback) CUDA_EMU_BY_HANDLE(cuLaunchHostFunc) CUDA_EMU_BY_HANDLE(cuStreamDestroy)
  CUDA_EMU_BY_HANDLE(cuEventRecord) CUDA_EMU_BY_HANDLE(cuEventSynchronize) CUDA_EMU_BY_HANDLE(cuEventQuery) CUDA_EMU_BY_HANDLE(cuEventElapsedTime) CUDA_EMU_BY_HANDLE(cuEventDestroy)
  CUDA_EMU_BY_HANDLE(cuMemAllocFromPoolAsync) CUDA_EMU_BY_HANDLE(cuMemFreeAsync) CUDA_EMU_BY_HANDLE(cuMemFree) CUDA_EMU_BY_HANDLE(cuMemFreeHost) CUDA_EMU_BY_HANDLE(cuMemcpyAsync)
  CUDA_EMU_BY_HANDLE(cuMemsetD8Async) CUDA_EMU_BY_HANDLE(cuMemsetD16Async) CUDA_EMU_BY_HANDLE(cuMemsetD32Async) CUDA_EMU_BY_HANDLE(cuPointerGetAttribute) CUDA_EMU_BY_HANDLE(cuPointerGetAttributes)
#undef CUDA_EMU_BY_HANDLE
  return nullptr;
}
inline CUresult cuda_emu_driver_function(const char* name, void** to, int version, cuuint64_t flags, CUdriverProcAddressQueryResult* result) {
  void* const mine = !strcmp(name, "cuFuncLoad") ? reinterpret_cast<void*>(&cuda_emu_load_kernel) : !strcmp(name, "cuFuncGetAttribute") ? reinterpret_cast<void*>(&cuda_emu_kernel_attribute)
                   : !strcmp(name, "cuFuncSetAttribute") ? reinterpret_cast<void*>(&cuda_emu_set_kernel_attribute) : cuda_emu_find_by_handle(name, version);
  if (!mine) return cuGetProcAddress_v2(name, to, version, flags, result);
  *to = mine;
  if (result) *result = CU_GET_PROC_ADDRESS_SUCCESS;
  return CUDA_SUCCESS;
}
inline void* cuda_emu_driver_symbol(void*, const char* name) { return strcmp(name, "cuGetProcAddress_v2") ? nullptr : reinterpret_cast<void*>(&cuda_emu_driver_function); }
#pragma push_macro("dlopen")
#pragma push_macro("dlsym")
#define dlopen cuda_emu_open_driver
#define dlsym cuda_emu_driver_symbol
#endif

#include_next <cuda/__driver/driver_api.h>

#ifdef CUDA_EMU_CCCL
#pragma pop_macro("dlsym")
#pragma pop_macro("dlopen")
#endif

#endif
