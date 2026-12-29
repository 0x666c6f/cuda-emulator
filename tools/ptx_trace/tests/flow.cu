// SPDX-License-Identifier: Apache-2.0
// Compile this same source with nvcc and with the host compiler. The device
// never sees the hooks. All stores are checked, including the atomic sums.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#ifdef REFERENCE_NO_HEADER
#define CUDA_EMULATOR_PTX_COUNT(...) ((void)0)
#else
#include "../grid.h"
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define GPU(x) do { if ((x) != cudaSuccess) std::abort(); } while (0)
#else
#include "cuda_builtins.h"
#endif

using U = std::uint32_t;
constexpr U groups = 7, width = 128, extent = groups * width * 8;
constexpr U words = groups * width, buckets = groups * 4;
#if defined(CUDA_EMULATOR_PTX_TRACE) && CUDA_EMULATOR_PTX_TRACE
using namespace emu::ptx_trace;
static Grid* trace;
static const std::vector<Site> sites = {
    {Load, 4, {1}}, {SharedStore, 4, {}, {1}}, {BlockBarrier}, {SharedLoad, 4, {2}},
    {Branch}, {Logic, 0, {3}, {1, 2}}, {Integer, 0, {3}, {1, 2}},
    {Shuffle, 0, {4}, {3}}, {Atomic, 4, {}, {4}}, {Store, 4, {}, {4}}};
#define EVENT(action) CUDA_EMULATOR_PTX_COUNT(trace->lane(blockIdx.x, threadIdx.x).action)
#else
#define EVENT(action) CUDA_EMULATOR_PTX_COUNT(action)
#endif

__global__ void flow(const U* input, U* output, U* totals, U spacing, U bank) {
  __shared__ U tile[width];
  const U tid = threadIdx.x, index = blockIdx.x * width + tid;
  const U from = index * spacing;
  EVENT(access(0, std::uintptr_t(input + from)));
  const U x = input[from];
  EVENT(access(1, 4 * tid));
  tile[tid] = x;
  EVENT(step(2));
  __syncthreads();
  const U at = (tid * bank) % width;
  EVENT(access(3, 4 * at));
  const U y = tile[at];
  EVENT(branch(4, (tid & 1u) != 0));
  U z;
  if (tid & 1u) {
    EVENT(step(5));
    z = x ^ y;
  } else {
    EVENT(step(6));
    z = x + y;
  }
  EVENT(step(7));
  const U result = __shfl_xor_sync(0xffffffffu, z, 1);
  U* entry = totals + blockIdx.x * 4 + (tid & 3);
  EVENT(access(8, std::uintptr_t(entry)));
  atomicAdd(entry, result);
  EVENT(access(9, std::uintptr_t(output + index)));
  output[index] = result;
}

alignas(128) static U data[extent], values[words], sums[buckets];
int main(int argc, char** argv) {
  U repeat = argc > 1 ? unsigned(std::atoi(argv[1])) : 1;
  if (!repeat) return 2;
  for (U j = 0; j < extent; ++j) data[j] = (j * 0x9e3779b9u) ^ (j * j + 31u);
#ifdef __CUDACC__
  U *x, *y, *s;
  GPU(cudaMalloc(&x, sizeof(data)));
  GPU(cudaMalloc(&y, sizeof(values)));
  GPU(cudaMalloc(&s, sizeof(sums)));
  GPU(cudaMemcpy(x, data, sizeof(data), cudaMemcpyHostToDevice));
  cudaFuncAttributes attr;
  GPU(cudaFuncGetAttributes(&attr, flow));
  int resident;
  GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, flow, width, 0));
  std::fprintf(stderr, "regs %d static %zu resident %d\n", attr.numRegs, attr.sharedSizeBytes, resident);
#else
  alignas(128) static thread_local unsigned char scratch[4096];
  emu::shared_region(scratch, sizeof(scratch));
#endif
  auto start = std::chrono::steady_clock::now();
  for (U round = 0; round < repeat; ++round) {
    for (U scattered = 0; scattered < 2; ++scattered) {
      const U stride = scattered ? 8 : 1, bank = scattered ? 4 : 1;
#ifdef __CUDACC__
      GPU(cudaMemset(s, 0, sizeof(sums)));
      flow<<<groups, width>>>(x, y, s, stride, bank);
      GPU(cudaGetLastError());
      GPU(cudaMemcpy(values, y, sizeof(values), cudaMemcpyDeviceToHost));
      GPU(cudaMemcpy(sums, s, sizeof(sums), cudaMemcpyDeviceToHost));
#else
      std::memset(sums, 0, sizeof(sums));
#if defined(CUDA_EMULATOR_PTX_TRACE) && CUDA_EMULATOR_PTX_TRACE
      Grid current(sites, groups, width, {{"data", data, sizeof(data)}, {"values", values, sizeof(values)},
                                          {"sums", sums, sizeof(sums)}});
      trace = &current;
#endif
      emu::run_grid(dim3(groups), dim3(width), 0, [&] { flow(data, values, sums, stride, bank); });
#if defined(CUDA_EMULATOR_PTX_TRACE) && CUDA_EMULATOR_PTX_TRACE
      if (argc != 3 || repeat != 1) return 3;
      std::ofstream out(std::string(argv[2]) + (scattered ? "-scattered.json" : "-linear.json"));
      current.write(out, scattered ? "scattered" : "linear", FLOW_REGS, FLOW_SMEM);
      trace = nullptr;
#endif
#endif
      if (round + 1 == repeat) {
        if (std::fwrite(values, sizeof(values), 1, stdout) != 1 ||
            std::fwrite(sums, sizeof(sums), 1, stdout) != 1) return 4;
      }
    }
  }
  auto end = std::chrono::steady_clock::now();
  if (repeat > 1) std::fprintf(stderr, "%lld\n", static_cast<long long>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()));
#ifdef __CUDACC__
  GPU(cudaFree(s));
  GPU(cudaFree(y));
  GPU(cudaFree(x));
#endif
}
