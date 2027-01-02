// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_BLOCK_OCCUPANCY_H
#define CUDA_EMU_BLOCK_OCCUPANCY_H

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

}  // namespace emu

#endif
