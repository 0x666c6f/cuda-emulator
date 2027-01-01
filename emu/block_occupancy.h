// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_BLOCK_OCCUPANCY_H
#define CUDA_EMU_BLOCK_OCCUPANCY_H

#include <stddef.h>
#include "driver_types.h"

namespace emu {

// Scope a caller-supplied profile for an empty GB10 kernel with four registers,
// zero static shared memory, and the default 48 KiB dynamic limit.
class EmptyKernelOccupancyBinding {
 public:
  explicit EmptyKernelOccupancyBinding(const void* kernel);
  ~EmptyKernelOccupancyBinding();
  EmptyKernelOccupancyBinding(const EmptyKernelOccupancyBinding&) = delete;
  EmptyKernelOccupancyBinding& operator=(const EmptyKernelOccupancyBinding&) = delete;

  static bool contains(const void* kernel);

 private:
  const void* kernel_;
  EmptyKernelOccupancyBinding* previous_;
  static thread_local EmptyKernelOccupancyBinding* current_;
};

/* Kernels that objects of nvcc registered (nvcc_objects.cpp): their answer, and true; false for any other pointer, which the functions
 * of block_occupancy.cpp answer as before. */
bool objects_occupancy_active(int* blocks, const void* kernel, int threads, size_t bytes, unsigned flags, cudaError_t* answer);
bool objects_occupancy_available(size_t* bytes, const void* kernel, int blocks, int threads, cudaError_t* answer);

}  // namespace emu

#endif
