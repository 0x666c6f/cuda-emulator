// SPDX-License-Identifier: Apache-2.0
// Blocks of any shape, also with a last warp that is not full: CUDA source for nvcc and for the emulator. shapes FILE writes what each thread saw.
// On the emulator, shapes FILE together has all blocks of a grid there at once.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#ifndef CUDA_EMULATOR_NVCC_H
#include <cuda_runtime.h>
#endif
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
constexpr int kWords = 60;
struct Row { unsigned w[kWords]; };
struct Out {
  unsigned* to;
  __device__ void operator()(unsigned v) { *to++ = v; }
};

// What thread `n` of a block sees.
__global__ void seen(Row* rows) {
#ifdef CUDA_EMULATOR_NVCC_H
  unsigned* const shared = reinterpret_cast<unsigned*>(emu::B.sm);
#else
  extern __shared__ unsigned shared[];
#endif
  const unsigned threads = blockDim.x * blockDim.y * blockDim.z, n = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const unsigned block = blockIdx.x + gridDim.x * blockIdx.y, lane = n % 32, first = n - lane, lanes = threads - first < 32 ? threads - first : 32, all = lanes == 32 ? ~0u : (1u << lanes) - 1;
  Row& row = rows[block * threads + n];
  Out out = {row.w};
  out(threadIdx.x | threadIdx.y << 10 | threadIdx.z << 20), out(blockIdx.x | blockIdx.y << 16);
  // Warps: 32 threads that follow each other, x first, then y, then z.
  out(__ballot_sync(~0u, 1)), out(__ballot_sync(~0u, threadIdx.x % 3 == 1)), out(__ballot_sync(all, n & 1));
  out(__any_sync(~0u, n == threads - 1)), out(__all_sync(~0u, n != threads - 1)), out(__all_sync(~0u, 1));
  out(__shfl_sync(~0u, n, 0)), out(__shfl_sync(~0u, n, lanes - 1)), out(__shfl_sync(~0u, n * 7, (lane * 5 + 3) % lanes));
  out(__shfl_xor_sync(~0u, n, (lane ^ 1) < lanes ? 1 : 0)), out(__shfl_down_sync(~0u, n, lane + 1 < lanes ? 1 : 0)), out(__shfl_up_sync(~0u, n, lane ? 1 : 0));
  out(__reduce_add_sync(~0u, n)), out(__reduce_max_sync(~0u, n ^ 21u)), out(__reduce_or_sync(~0u, 1u << lane));
  int same;
  out(__match_any_sync(~0u, threadIdx.x % 4)), out(__match_all_sync(~0u, first, &same)), out(same);
  __syncwarp();
  // The part of a warp in which n is odd meets by itself.
  if (n & 1) out(__ballot_sync(all & 0xAAAAAAAAu, threadIdx.x & 2)), out(__shfl_sync(all & 0xAAAAAAAAu, n, 1));
  else out(__ballot_sync(all & 0x55555555u, threadIdx.x & 2)), out(__shfl_sync(all & 0x55555555u, n, 0));
  __syncwarp();
  // Shared memory behind a barrier of the block, and the barriers that count.
  shared[n] = n * 3 + block;
  __syncthreads();
  out(shared[threads - 1 - n]), out(shared[(n * 11 + 5) % threads]);
  out(__syncthreads_count(threadIdx.y == 0)), out(__syncthreads_and(threadIdx.x < 5)), out(__syncthreads_or(n == 3));
  shared[n] = 0;
  __syncthreads();
  atomicAdd(shared, n + 1);
  __syncthreads();
  out(shared[0]);
  __syncthreads();
  // Turns of the lanes of a warp, by a value that the last one makes.
  unsigned sum = 0;
  for (unsigned i = 0; i < lanes; i++) sum = sum * 31 + __shfl_sync(~0u, sum ^ n, i);
  out(sum);
  __syncthreads();
  if (n % 32 == 0) shared[n / 32] = __ballot_sync(1u, 1) + n;
  __syncthreads();
  out(shared[n / 32]), out(shared[(threads - 1) / 32]);
  // The groups of cooperative_groups.h.
  const auto whole = cg::this_thread_block();
  out(whole.size()), out(whole.thread_rank()), out(whole.thread_index().y);
  const auto tile = cg::tiled_partition(whole, 8);
  out(tile.size()), out(tile.thread_rank());
  const auto fixed = cg::tiled_partition<16>(whole);
  out(fixed.size()), out(fixed.thread_rank());
  if (threadIdx.x % 2) {
    const auto odd = cg::coalesced_threads();
    out(odd.size()), out(odd.thread_rank());
  } else out(0), out(0);
  // CUDA leaves open what a lane reads from one that the warp does not have. A GB10 gives 0.
  out(__shfl_sync(~0u, n + 1, 31)), out(__shfl_down_sync(~0u, n + 1, 3)), out(__shfl_xor_sync(~0u, n + 1, 16));
}

__global__ void starts(Row* rows) {  // without a barrier or a warp instruction
  const unsigned threads = blockDim.x * blockDim.y * blockDim.z, n = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const unsigned block = blockIdx.x + gridDim.x * blockIdx.y;
  rows[block * threads + n].w[0] = n + 1000 * block;
}

static const dim3 kShapes[] = {{1, 1, 1}, {2, 1, 1}, {7, 1, 1}, {31, 1, 1}, {32, 1, 1}, {33, 1, 1}, {40, 1, 1}, {100, 1, 1}, {1000, 1, 1}, {1024, 1, 1}, {8, 4, 1}, {4, 4, 1}, {16, 16, 1}, {5, 3, 1}, {3, 5, 7},
                               {1, 1, 64}, {32, 32, 1}, {2, 3, 4}, {1, 40, 1}, {64, 16, 1}, {17, 1, 9}, {10, 10, 10}, {1, 1024, 1}, {12, 5, 2}};
int main(int argc, char** argv) {
  FILE* f = argc >= 2 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
#ifdef CUDA_EMULATOR_NVCC_H
  alignas(128) static thread_local unsigned char region[16384];
  emu::shared_region(region, sizeof region);
  if (argc == 3) emu::blocks_together(6, [] { emu::shared_region(region, sizeof region); });
#endif
  for (const dim3 block : kShapes) {
    const unsigned threads = block.x * block.y * block.z, blocks = 6;
    std::vector<Row> rows(2 * blocks * threads);
    Row* p;
    cudaMalloc(&p, rows.size() * sizeof(Row)), cudaMemset(p, 0, rows.size() * sizeof(Row));
#ifdef CUDA_EMULATOR_NVCC_H
    emu::run_grid(dim3(3, 2), block, threads * 4, [&] { seen(p); });
    emu::run_grid(dim3(3, 2), block, 0, [&] { starts(p + blocks * threads); });
#else
    seen<<<dim3(3, 2), block, threads * 4>>>(p);
    starts<<<dim3(3, 2), block>>>(p + blocks * threads);
#endif
    if (cudaMemcpy(rows.data(), p, rows.size() * sizeof(Row), cudaMemcpyDeviceToHost) != cudaSuccess) return printf("the kernel failed\n"), 1;
    cudaFree(p);
    char head[64] = {};
    snprintf(head, sizeof head, "%ux%ux%u %zu", unsigned(block.x), unsigned(block.y), unsigned(block.z), rows.size() * sizeof(Row));
    fwrite(head, 1, 64, f), fwrite(rows.data(), sizeof(Row), rows.size(), f);
  }
  return fclose(f) ? 3 : 0;
}
