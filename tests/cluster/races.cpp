// SPDX-License-Identifier: Apache-2.0
// The race check with clusters: what the cluster barrier and the cluster fence order, in shared memory of any block and in global memory. Synthetic, on the CPU.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "shared_races.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()
alignas(128) thread_local uint32_t smem[2048];
alignas(256) uint32_t data[2048];
uint32_t* at_rank(uint32_t* p, uint32_t rank) { return static_cast<uint32_t*>(__cluster_map_shared_rank(p, rank)); }
uint32_t look(uint32_t* p) { return *(volatile uint32_t*)p; }
volatile uint32_t sink;
const char kShared[] = "a data race in shared memory", kGlobal[] = "a data race in global memory";
typedef void (*Step)();
void none() {}
void relaxed_alone() { __cluster_barrier_arrive_relaxed(); __cluster_barrier_wait(); }
void relaxed_behind_fence() { __threadfence_cluster(); relaxed_alone(); }
void relaxed_behind_block_fence() { __threadfence_block(); relaxed_alone(); }
void meet() { META; }
void own_block() { __syncthreads(); }

// Without order a word can be the old one. Then the check has to stop the launch, and not the kernel.
template <Step Between>
void want(uint32_t got, uint32_t right) {
  sink = got;  // or the compiler leaves the read out
  if ((Between == meet || Between == relaxed_behind_fence) && got != right) emu::stop("another word");
}
// Each block reads what the next one wrote in its own memory.
template <Step Between>
void read_other() {
  smem[T] = 10 * blockIdx.x + T;
  META;
  smem[T] += 1;
  Between();
  const uint32_t to = (RANK + 1) % SIZE;
  want<Between>(at_rank(smem, to)[(T + 5) % 64], 10 * (blockIdx.x - RANK + to) + (T + 5) % 64 + 1);
  META;
}
// Each block writes into the memory of the next one, which reads it.
template <Step Between>
void write_other() {
  META;
  at_rank(smem, (RANK + 1) % SIZE)[T] = T + 100;
  Between();
  want<Between>(smem[63 - T], 163 - T);
  META;
}
template <Step Between>
void through_global() {
  static_assert(sizeof data / 4 >= 64 * 8 * 3 && sizeof data / 4 >= 64 * 2 * 8, "a word for each thread of the largest launches below");
  const uint32_t mine = 64 * blockIdx.x + T, other = 64 * (blockIdx.x - RANK + (RANK + 1) % SIZE) + T;
  data[mine] = mine;
  Between();
  want<Between>(data[other], other);
}
void between_arrive_and_wait() {
  META;
  __cluster_barrier_arrive();
  smem[T] = 1;
  __cluster_barrier_wait();
  at_rank(smem, RANK ^ 1)[T] = 2;
  META;
}
// A word from rank 0 to rank 1, and a flag behind it. The flag is in shared memory of rank 1.
template <Step Before, Step Behind>
void flag() {
  if (T == 0) smem[0] = 0;
  META;
  if (T == 0 && RANK == 0) {
    *at_rank(smem + 1, 1) = 9;
    data[__clusterIdx().x] = 9;
    Before();
    atomicAdd(at_rank(smem, 1), 1u);
  }
  if (T == 0 && RANK == 1) {
    while (!look(smem)) __threadfence_block();
    Behind();
    if (smem[1] != 9 || data[__clusterIdx().x] != 9) emu::stop("another word");
  }
  META;
}
// The same from one cluster to another, through global memory. Blocks 0 and 2 are of different clusters.
template <Step Fence>
void other_cluster() {
  if (T == 0 && blockIdx.x == 0) { data[1] = 5; Fence(); atomicAdd(data, 1u); }
  if (T == 0 && blockIdx.x == 2) {
    while (!look(data)) __threadfence_block();
    Fence();
    if (data[1] != 5) emu::stop("another word");
  }
}
}  // namespace

int main() {
  emu::shared_region(smem, sizeof smem);
  for (uint32_t size : {2u, 3u, 8u})
    for (uint64_t seed : {1ull, 2ull, 3ull}) {
      const auto each = [&](const char* name, const char* error, Step kernel, uint32_t of = 0) {
        const uint32_t n = of ? of : size;
        one(std::string(name) + ", " + std::to_string(n) + " blocks, seed " + std::to_string(seed), error, [=] {
          emu::B.rng = seed;
          for (uint32_t& d : data) d = 0;
          emu::register_global_memory(data, sizeof data);
          emu::blocks_together(2 * n, [] { emu::shared_region(smem, sizeof smem); });
          emu::run_grid(2 * n, 64, n, 256, kernel);
          if (!emu::shared_accesses_checked() && !emu::global_accesses_checked()) emu::stop("nothing was checked");
        });
      };
      each("reads another block behind the barrier", nullptr, read_other<meet>);
      each("reads another block without it", kShared, read_other<none>);
      each("reads another block behind a relaxed arrival", kShared, read_other<relaxed_alone>);
      each("reads another block behind a relaxed arrival and a fence", nullptr, read_other<relaxed_behind_fence>);
      each("reads another block behind a relaxed arrival and a block fence", kShared, read_other<relaxed_behind_block_fence>);
      each("writes to another block before the barrier", nullptr, write_other<meet>);
      each("writes to another block without it", kShared, write_other<own_block>);
      each("global memory with the barrier", nullptr, through_global<meet>);
      each("global memory with a relaxed arrival", kGlobal, through_global<relaxed_alone>);
      // Half of the preferred clusters are there, and regular ones in place of the others.
      const auto mixed = [&](const char* name, const char* error, Step kernel) {
        one(std::string(name) + " in preferred and regular clusters, " + std::to_string(size) + " blocks, seed " + std::to_string(seed), error, [=] {
          emu::B.rng = seed;
          for (uint32_t& d : data) d = 0;
          emu::register_global_memory(data, sizeof data);
          emu::blocks_together(4 * size, [] { emu::shared_region(smem, sizeof smem); });
          emu::choose_clusters([](uint3 at) { return at.x % 2 == 0; });
          emu::run_grid(8 * size, 64, size, 256, kernel, false, 2 * size);
        });
      };
      if (size < 8) {  // twice that is more than a preferred cluster has
        mixed("reads another block behind the barrier", nullptr, read_other<meet>);
        mixed("reads another block without it", kShared, read_other<none>);
        mixed("global memory with the barrier", nullptr, through_global<meet>);
        mixed("global memory with a relaxed arrival", kGlobal, through_global<relaxed_alone>);
      }
      if (size > 2) continue;
      each("a write between arrival and wait", kShared, between_arrive_and_wait, 2);
      each("a flag with cluster fences", nullptr, flag<__threadfence_cluster, __threadfence_cluster>, 2);
      each("a flag with a wider fence", nullptr, flag<__threadfence, __threadfence_cluster>, 2);
      each("a flag with a wider fence behind", nullptr, flag<__threadfence_cluster, __threadfence>, 2);
      each("a flag with a block fence before", "a data race in", flag<__threadfence_block, __threadfence_cluster>, 2);
      each("a flag with a block fence behind", "a data race in", flag<__threadfence_cluster, __threadfence_block>, 2);
      each("a flag without a fence", "a data race in", flag<none, none>, 2);
      each("another cluster, with a fence for all", nullptr, other_cluster<__threadfence>, 2);
      each("another cluster, with a cluster fence", kGlobal, other_cluster<__threadfence_cluster>, 2);
      // Blocks 0 and 2 are of one cluster only if it is the preferred one.
      for (bool preferred : {false, true})
        one(std::string("blocks 0 and 2, with a cluster fence, ") + (preferred ? "preferred" : "regular") + ", seed " + std::to_string(seed), preferred ? nullptr : kGlobal, [=] {
          emu::B.rng = seed;
          for (uint32_t& d : data) d = 0;
          emu::register_global_memory(data, sizeof data);
          emu::blocks_together(4, [] { emu::shared_region(smem, sizeof smem); });
          emu::choose_clusters([=](uint3) { return preferred; });
          emu::run_grid(4, 64, 2, 256, other_cluster<__threadfence_cluster>, false, 4);
        });
    }
  return told();
}
