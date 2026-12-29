// SPDX-License-Identifier: Apache-2.0
#ifdef __CUDACC__
#include <cooperative_groups/memcpy_async.h>
#else
#include "cpu_adapter.h"
#endif
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
namespace fixture {
constexpr unsigned block_size = 64, blocks = 5, stages = 4;
constexpr unsigned slot = 640, guard = 16, shared_bytes = 3 * slot;

__host__ __device__ constexpr unsigned batch_size(unsigned batch) {
  const unsigned sizes[] = {16, 80, 560};
  return sizes[batch];
}
constexpr unsigned sentinel = 0x5b;

struct Result {
  unsigned ran, members, errors[stages], early[stages];
};

__host__ __device__ unsigned char sample(unsigned b, unsigned batch, unsigned i) {
  return 1 + (13 * i + 39 * batch + 53 * b) % 80;
}

template<class G>
__device__ void snapshot(const G& group, unsigned char* sm, Result& r, unsigned char* trace, unsigned stage) {
  if (group.thread_rank() == 0) {
    for (unsigned j = 0; j < 3; ++j) {
      for (unsigned i = 0; i < slot; ++i) {
        const bool payload = i >= guard && i < guard + batch_size(j);
        const unsigned offset = j * slot + i;
        if (!payload || j < stage) {
          const unsigned char value = sm[offset];
          r.errors[stage] += value != (payload ? sample(blockIdx.x, j, i - guard) : sentinel);
          if (stage) trace[(stage - 1) * shared_bytes + offset] = value;
        }
#ifndef __CUDACC__
        else r.early[stage] += sm[j * slot + i] == sample(blockIdx.x, j, i - guard);
#endif
      }
    }
  }
  group.sync();
}

template<class G>
__device__ void exercise(const G& group, unsigned char* sm, const unsigned char* src, Result& r, unsigned char* trace) {
  if (group.thread_rank() == 0) {
    r.ran = 1;
    r.members = group.size();
  }
  for (unsigned j = 0; j < 3; ++j)
    cg::memcpy_async(group, sm + j * slot + guard, src + j * slot + guard, size_t(batch_size(j)));
#ifndef __CUDACC__
  group.sync();
  snapshot(group, sm, r, trace, 0);
#endif
  cg::wait_prior<2>(group);
  snapshot(group, sm, r, trace, 1);
  cg::wait_prior<1>(group);
  snapshot(group, sm, r, trace, 2);
  cg::wait(group);
  snapshot(group, sm, r, trace, 3);

  // Reuse the pipeline after draining it. Only one group member needs work.
  cg::memcpy_async(group, sm + guard, src + slot + guard, size_t(16));
  cg::wait_prior<0>(group);
  if (group.thread_rank() == 0) {
    for (unsigned i = 0; i < shared_bytes; ++i) {
      const unsigned j = i / slot, offset = i % slot;
      unsigned expected = sentinel;
      if (offset >= guard && offset < guard + batch_size(j))
        expected = sample(blockIdx.x, j == 0 ? 1 : j, offset - guard);
      trace[3 * shared_bytes + i] = sm[i];
      r.errors[3] += sm[i] != expected;
    }
  }
}

__global__ void sweep(const unsigned char* src, Result* out, unsigned char* trace) {
#ifdef __CUDACC__
  __shared__ __align__(16) unsigned char memory[shared_bytes];
  unsigned char* sm = memory;
#else
  unsigned char* sm = emu::B.sm;
#endif
  const auto block = cg::this_thread_block();
  const unsigned t = threadIdx.x, b = blockIdx.x;
  for (unsigned i = t; i < shared_bytes; i += block_size) sm[i] = sentinel;
  block.sync();
  src += b * shared_bytes;
  trace += b * stages * shared_bytes;
  Result& r = out[b * block_size + t];
  if (b == 0) exercise(block, sm, src, r, trace);
  else if (b == 1) {
    const auto tile = cg::tiled_partition<8>(block);
    if (t / 8 == 3) exercise(tile, sm, src, r, trace);
  } else if (b == 4) {
    const auto tile = cg::tiled_partition<32>(block);
    if (t >= 32) exercise(tile, sm, src, r, trace);
  } else if (t < 32 && ((b == 2 ? 0x84210428u : 0x80000000u) & (1u << t))) {
    exercise(cg::coalesced_threads(), sm, src, r, trace);
  }
}
} // namespace fixture

#ifdef __CUDACC__
static void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    exit(1);
  }
}
#define CHECK(call) check_cuda((call), #call)
#endif

int main() {
  using namespace fixture;
  alignas(16) static unsigned char input[blocks * shared_bytes];
  static Result results[blocks * block_size]{};
  static unsigned char trace[blocks * stages * shared_bytes]{};
  for (unsigned b = 0; b < blocks; ++b)
    for (unsigned j = 0; j < 3; ++j)
      for (unsigned i = 0; i < batch_size(j); ++i)
        input[b * shared_bytes + j * slot + guard + i] = sample(b, j, i);
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  fprintf(stderr, "%s sm_%d%d\n", prop.name, prop.major, prop.minor);
  if (prop.major != 12 || prop.minor != 1) return 2;
  unsigned char *device_input, *device_trace;
  Result* device_results;
  CHECK(cudaMalloc(&device_input, sizeof input));
  CHECK(cudaMalloc(&device_trace, sizeof trace));
  CHECK(cudaMalloc(&device_results, sizeof results));
  CHECK(cudaMemcpy(device_input, input, sizeof input, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(device_trace, 0, sizeof trace));
  CHECK(cudaMemset(device_results, 0, sizeof results));
  sweep<<<blocks, block_size>>>(device_input, device_results, device_trace);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(results, device_results, sizeof results, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(trace, device_trace, sizeof trace, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device_results));
  CHECK(cudaFree(device_trace));
  CHECK(cudaFree(device_input));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, block_size, shared_bytes, [&] {
    sweep(input, results, trace);
  });
#endif
  return fwrite(results, sizeof results, 1, stdout) == 1 &&
         fwrite(trace, sizeof trace, 1, stdout) == 1 && !fflush(stdout) ? 0 : 1;
}
