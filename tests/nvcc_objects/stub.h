// SPDX-License-Identifier: Apache-2.0
// What nvcc puts into every object in place of a kernel, for sources that a machine without nvcc compiles
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

extern "C" {
void** __cudaRegisterFatBinary(void*);
void __cudaRegisterFatBinaryEnd(void**);
void __cudaUnregisterFatBinary(void**);
char __cudaInitModule(void**);
void __cudaRegisterFunction(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*);
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int);
void __cudaRegisterManagedVar(void**, void**, char*, const char*, int, size_t, int, int);
cudaError_t __cudaPopCallConfiguration(dim3*, dim3*, size_t*, void*);
cudaError_t __cudaGetKernel(cudaKernel_t*, const void*);
cudaError_t __cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
// The functions that the emulator's headers have as templates for its own C++
struct cudaFuncAttributes {
  size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
  int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion, cacheModeCA, maxDynamicSharedSizeBytes, preferredShmemCarveout;
};
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*);
cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int*, const void*, int, size_t);
cudaError_t cudaLaunchCooperativeKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();

}

template <auto Self, class... A>
static void stub(A... a) {
  void* arguments[] = {&a...};
  static cudaKernel_t kernel;
  static const bool there = __cudaGetKernel(&kernel, reinterpret_cast<const void*>(Self)) == cudaSuccess;
  (void)there;
  dim3 grid, block;
  size_t shared;
  cudaStream_t stream;
  if (__cudaPopCallConfiguration(&grid, &block, &shared, &stream) == cudaSuccess) __cudaLaunchKernel(kernel, grid, block, arguments, shared, stream);
}
static void** handle;
template <class F>
static void kernel(F* host, const char* name) { __cudaRegisterFunction(handle, reinterpret_cast<const char*>(host), const_cast<char*>(name), name, -1, nullptr, nullptr, nullptr, nullptr, nullptr); }
template <class T>
static void variable(T& host, const char* name, bool constant = false) { __cudaRegisterVar(handle, const_cast<char*>(reinterpret_cast<const char*>(&host)), const_cast<char*>(name), name, 0, sizeof host, constant, 0); }
struct Launch {  // the parts of <<<...>>> that a launch leaves out
  dim3 grid, block;
  size_t shared = 0;
  cudaStream_t stream = nullptr;
};
static unsigned push(Launch l) { return __cudaPushCallConfiguration(l.grid, l.block, l.shared, l.stream); }
// As in the headers of CUDA: the library knows the size
#define cudaGetSymbolSize(size, symbol) cudaGetSymbolSize(size, static_cast<const void*>(&(symbol)))
#define RUN(kernel, ...) if (!push({__VA_ARGS__})) kernel
