// SPDX-License-Identifier: Apache-2.0
// main.cpp CASE [TOGETHER]: the launches of kernel.cu, and their words. CASE 0 to 5, so that one that stops leaves the others.
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
#include "launch_ex.h"
alignas(128) static thread_local unsigned char launch_memory[2048 + 4096];
#define KNOWN(v) emu::shared_variable(v, sizeof(v), __alignof__(v))
#endif
#include "kernel.cu"

struct Shape { int blocks, threads, bytes, variable; };
static const Shape kShapes[] = {{1, 64, 64, 0}, {6, 96, 1000, 0}, {5, 256, 2048, 0}, {1, 64, 64, 1}, {6, 96, 1000, 1}};

int main(int argc, char** argv) {
  const int which = argc > 1 ? atoi(argv[1]) : -1;
  if (which < 0 || which > 5) return 9;
  const Shape s = which < 5 ? kShapes[which] : Shape{6, 96, 1000, 0};
  const size_t all = size_t(s.blocks) * s.threads * COLUMNS;
  std::vector<uint32_t> host(all);
#ifdef CUDA_EMU_NVCC
  const auto ready = [] { emu::shared_region(launch_memory, sizeof launch_memory); };
  ready();
  const int together = argc > 2 ? atoi(argv[2]) : which == 5 ? 2 : s.blocks > 1 ? 3 : 1;
  emu::blocks_together(together, ready);
#ifndef PLAIN
  emu::device_shared_addresses(true, s.variable ? 80 : 0);
#endif
  std::vector<size_t> numbers(2 * s.blocks);
  uint32_t* const out = host.data();
  size_t* const n = numbers.data();
  if (which == 5) {
    cudaLaunchConfig_t config = {};
    config.gridDim = s.blocks, config.blockDim = s.threads, config.dynamicSmemBytes = s.bytes;
    cudaLaunchAttribute cluster = {};
    cluster.id = cudaLaunchAttributeClusterDimension, cluster.val.clusterDim.x = 2, cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
    config.attrs = &cluster, config.numAttrs = 1;
    cudaLaunchKernelEx(&config, in_cluster, out);
  } else {
    emu::run_grid(s.blocks, s.threads, s.bytes, [&] { s.variable ? publish_with_variable(n) : publish(n); });
    emu::run_grid(s.blocks, s.threads, s.bytes, [&] { s.variable ? look_with_variable(n, out) : look(n, out); });
  }
#else
  uint32_t* out;
  size_t* n;
  if (cudaMalloc(&out, 4 * all) != cudaSuccess || cudaMalloc(&n, 16 * s.blocks) != cudaSuccess) return 3;
  if (which == 5) {
    cudaLaunchConfig_t config = {};
    config.gridDim = s.blocks, config.blockDim = s.threads, config.dynamicSmemBytes = s.bytes;
    cudaLaunchAttribute cluster = {};
    cluster.id = cudaLaunchAttributeClusterDimension, cluster.val.clusterDim.x = 2, cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
    config.attrs = &cluster, config.numAttrs = 1;
    if (cudaLaunchKernelEx(&config, in_cluster, out) != cudaSuccess) return 4;
  } else if (s.variable) {
    publish_with_variable<<<s.blocks, s.threads, s.bytes>>>(n), look_with_variable<<<s.blocks, s.threads, s.bytes>>>(n, out);
  } else {
    publish<<<s.blocks, s.threads, s.bytes>>>(n), look<<<s.blocks, s.threads, s.bytes>>>(n, out);
  }
  if (cudaGetLastError() != cudaSuccess || cudaMemcpy(host.data(), out, 4 * all, cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
#endif
  fwrite(host.data(), 4, all, stdout);
  return fflush(stdout) != 0;
}
