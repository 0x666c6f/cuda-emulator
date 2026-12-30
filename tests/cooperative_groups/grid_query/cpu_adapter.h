// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cuda_builtins.h"

// Fixture adapter for grid metadata in the simulator's ordinary launch path.
namespace cooperative_groups {
class grid_group {
  friend grid_group this_grid();
  grid_group() = default;

  static unsigned long long product(dim3 dims) {
    return static_cast<unsigned long long>(dims.x) * dims.y * dims.z;
  }

  static unsigned long long linear(dim3 index, dim3 dims) {
    return (static_cast<unsigned long long>(index.z) * dims.y + index.y) * dims.x + index.x;
  }

 public:
  bool is_valid() const {
#ifdef CG_GRID_VALID_FAULT
    return true;
#else
    return false;
#endif
  }

  static dim3 dim_blocks() { return gridDim; }
  static dim3 group_dim() { return dim_blocks(); }
  static dim3 block_index() { return dim3(blockIdx.x, blockIdx.y, blockIdx.z); }
  static dim3 dim_threads() {
    return dim3(gridDim.x * blockDim.x, gridDim.y * blockDim.y, gridDim.z * blockDim.z);
  }
  static dim3 thread_index() {
    return dim3(blockIdx.x * blockDim.x + threadIdx.x,
                blockIdx.y * blockDim.y + threadIdx.y,
                blockIdx.z * blockDim.z + threadIdx.z);
  }

  static unsigned long long num_blocks() { return product(dim_blocks()); }
  static unsigned long long num_threads() { return num_blocks() * product(blockDim); }
  static unsigned long long size() { return num_threads(); }
  static unsigned long long block_rank() { return linear(block_index(), dim_blocks()); }
  static unsigned long long thread_rank() {
#ifdef CG_GRID_RANK_FAULT
    return linear(dim3(threadIdx.x, threadIdx.y, threadIdx.z), blockDim) * num_blocks() + block_rank();
#else
    return block_rank() * product(blockDim) + linear(dim3(threadIdx.x, threadIdx.y, threadIdx.z), blockDim);
#endif
  }
};

inline grid_group this_grid() { return grid_group(); }
}
