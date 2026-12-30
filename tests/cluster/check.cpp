// SPDX-License-Identifier: Apache-2.0
// Clusters in the emulator: all orders of small launches, what must stop, and what stays as it was. The numbers of a GB10 are in check.py.
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"
#include "launch_ex.h"

#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()
alignas(128) thread_local uint32_t smem[2048];
__shared__ uint32_t variable[8];
void region() { emu::shared_region(smem, sizeof smem); }
void expect(bool ok, const char* what) {
  if (ok) return;
  fprintf(stderr, "%s\n", what);
  _exit(1);
}
template <class V>
V* at_rank(V* p, uint32_t rank) { return static_cast<V*>(__cluster_map_shared_rank(p, rank)); }
void run(dim3 grid, dim3 cluster, const std::function<void()>& body, uint32_t threads = 32, uint32_t blocks = 12, uint64_t limit = 100000) {
  emu::blocks_together(blocks, region, limit);
  emu::run_grid(grid, threads, cluster, 256, body);
}
// Two blocks alone.
void pair(const std::function<void()>& body, uint32_t threads = 32) { run(2, 2, body, threads); }

// ---- every order in which the blocks of a launch can go on ----
struct Orders {
  uint64_t runs = 0;
  std::set<std::vector<uint32_t>> results;
};
// `launch` clears the output, runs and returns it. At each place where the emulator asks which block goes on, all answers are tried, the last place first.
// Behind the first `places` of them the lowest block goes on.
Orders all_orders(const std::function<std::vector<uint32_t>()>& launch, size_t places = SIZE_MAX) {
  struct Choice { uint32_t taken, of; };
  std::vector<Choice> path;
  Orders found;
  size_t at = 0;
  emu::choose_turns([&](uint32_t n) {
    if (at == places) return 0u;
    if (at == path.size()) path.push_back({0, n});
    if (path[at].of != n) emu::stop("the same choices, another launch");
    return path[at++].taken;
  });
  for (;;) {
    at = 0;
    emu::B.rng = 1;  // the lanes and warps go on in the same order each time
    found.results.insert(launch());
    found.runs++;
    if (found.runs > 200000) expect(false, "more orders than expected");
    while (!path.empty() && path.back().taken + 1 == path.back().of) path.pop_back();
    if (path.empty()) break;
    path.back().taken++;
  }
  emu::choose_turns({});
  return found;
}
// Each block writes into the next one's memory, and gives what it finds in its own. `barrier` has them meet between the two.
std::vector<uint32_t> pass_on(uint32_t blocks, bool barrier) {
  std::vector<uint32_t> out(blocks, 0);
  run(blocks, blocks, [&] {
    META;  // now every block runs, and no memory is set behind this
    if (T == 0) *at_rank(smem, (RANK + 1) % SIZE) = 100 + RANK;
    if (barrier) META;
    else __threadfence_cluster();
    if (T == 0) out[RANK] = smem[0];
    if (!barrier) META;  // or a block could end before the other one writes to it, which stops
  });
  return out;
}

// ---- the functions of a launch without clusters ----
void no_cluster(bool given) {
  const auto body = [&] {
    const dim3 one = __clusterDim(), grid = __clusterGridDimInClusters(), at = __clusterIdx(), in = __clusterRelativeBlockIdx();
    uint32_t local = 0;
    const bool ok = __clusterDimIsSpecified() == given && one.x * one.y * one.z == 1 && grid.x == 3 && grid.y == 2 && grid.z == 2 && at.x == blockIdx.x && at.y == blockIdx.y &&
                    at.z == blockIdx.z && in.x + in.y + in.z == 0 && RANK == 0 && SIZE == 1 && __cluster_map_shared_rank(smem + 9, 0) == smem + 9 &&
                    __cluster_map_shared_rank(variable + 3, 0) == variable + 3 && __isCtaShared(variable) && __isClusterShared(smem) && !__isClusterShared(&local);
    if (!ok) emu::stop("not as in a cluster of one");
    smem[T] = T;
    META;
    if (smem[63 - T] != 63 - T) emu::stop("the barrier did not hold");
    __syncthreads();
    META;
  };
  if (given) emu::run_grid(dim3(3, 2, 2), 64, dim3(1, 1, 1), 256, body);
  else emu::run_grid(dim3(3, 2, 2), 64, 256, body);
}

void one_lane_spins(uint32_t* flag) { while (!*(volatile uint32_t*)flag) __threadfence_cluster(); }
}  // namespace

int main() {
  region();
  one("all orders of two blocks that meet", nullptr, [] {
    const Orders o = all_orders([] { return pass_on(2, true); });
    printf("two blocks that meet: %llu orders\n", (unsigned long long)o.runs);
    fflush(stdout);
    expect(o.results == std::set<std::vector<uint32_t>>{{101, 100}}, "another result in one of them");
    expect(o.runs > 100, "too few orders");
  });
  one("all orders of two blocks that do not", nullptr, [] {
    const Orders o = all_orders([] { return pass_on(2, false); }, 9);
    printf("two blocks that do not: %llu orders, %zu results\n", (unsigned long long)o.runs, o.results.size());
    fflush(stdout);
    // A block finds the pattern of new shared memory if it looks before the other one writes. Not both can: the last one to write comes before its own look.
    expect(o.results == std::set<std::vector<uint32_t>>{{101, 100}, {0xCDCDCDCDu, 100}, {101, 0xCDCDCDCDu}}, "not the results that a missing barrier allows");
  });
  for (bool given : {false, true}) one(given ? "clusters of one block" : "no clusters", nullptr, [given] { no_cluster(given); });
  one("no clusters, side by side", nullptr, [] { emu::blocks_together(5, region); no_cluster(false); });
  one("three zeros are no cluster", nullptr, [] {
    emu::run_grid(2, 32, dim3(0, 0, 0), 64, [] { if (__clusterDimIsSpecified() || SIZE != 1) emu::stop("a cluster"); });
  });
  one("the next launch has no cluster", nullptr, [] {
    pair([] { META; });
    emu::blocks_together(1);
    no_cluster(false);
  });
  for (const char* order : {"ascending", "descending", "seeded:5"})
    for (uint32_t blocks : {6u, 11u, 12u, 24u, 36u})
      one(std::string("each block once, ") + order + ", " + std::to_string(blocks) + " at once", nullptr, [=] {
        setenv("CUDA_EMU_BLOCK_ORDER", order, 1);
        std::vector<uint32_t> runs(4 * 6 * 3), most(12);
        uint32_t now = 0, largest = 0;
        run(dim3(4, 6, 3), dim3(2, 3, 1), [&] {
          if (T == 0) runs[blockIdx.x + 4 * (blockIdx.y + 6 * blockIdx.z)]++, largest = std::max(largest, ++now);
          META;
          __syncthreads();
          META;
          if (T == 0) now--;
        }, 64, blocks);
        for (uint32_t r : runs) expect(r == 1, "a block did not run once");
        expect(largest <= blocks / 6 * 6 && largest >= 6, "not whole clusters at once");
      });
  one("a block keeps its votes, variables and memory", nullptr, [] {
    run(8, 4, [] {
      for (uint32_t i = 0; i < 5; i++) {
        variable[T % 8] = 10 * blockIdx.x + i;
        smem[T] = blockIdx.x;
        if (__syncthreads_or(RANK == 2 && T == 3) != int(RANK == 2)) emu::stop("the vote of another block");
        META;
        for (uint32_t r = 0; r < SIZE; r++)
          if (at_rank(variable, r)[T % 8] != 10 * (blockIdx.x - RANK + r) + i || at_rank(smem, r)[T] != blockIdx.x - RANK + r) emu::stop("the memory of another block");
        META;
      }
    });
  });
  one("warps of a block at a cluster barrier and at a block barrier", nullptr, [] {
    pair([] {
      __cluster_barrier_arrive();
      if (T < 32) __cluster_barrier_wait();
      __syncthreads();
      if (T >= 32) __cluster_barrier_wait();
    }, 64);
  });
  one("one lane waits for a word of another block", nullptr, [] {
    pair([] {
      if (T == 0) smem[0] = 0;
      META;
      if (T == 0 && RANK == 0) *at_rank(smem, 1) = 7;
      if (T == 0 && RANK == 1) one_lane_spins(smem);
      META;
    });
  });
  one("the address of a multicast", nullptr, [] {
    pair([] {
      const uint2 a = __cluster_map_shared_multicast(smem + 2, 2), v = __cluster_map_shared_multicast(variable + 5, 3);
      if (emu::cluster_multicast_target(a, 0) || emu::cluster_multicast_target(a, 1) != at_rank(smem + 2, 1)) emu::stop("the region");
      if (emu::cluster_multicast_target(v, 0) != at_rank(variable + 5, 0) || emu::cluster_multicast_target(v, 1) != at_rank(variable + 5, 1)) emu::stop("a variable");
      META;
    });
  });

  // ---- refused launches ----
  const auto refuse = [](const char* name, const char* words, dim3 grid, dim3 cluster, uint32_t blocks = 12, bool non_portable = false) {
    one(name, words, [=] {
      emu::blocks_together(blocks, region);
      emu::run_grid(grid, 32, cluster, 0, [] {}, non_portable);
    });
  };
  refuse("a cluster that does not divide x", "the dimensions of a cluster do not divide those of the grid", 6, 4);
  refuse("nor y", "the dimensions of a cluster do not divide those of the grid", dim3(2, 3, 1), dim3(2, 2, 1));
  refuse("nor z", "the dimensions of a cluster do not divide those of the grid", dim3(2, 2, 3), dim3(1, 1, 2));
  refuse("larger than the grid", "the dimensions of a cluster do not divide those of the grid", 4, 8);
  refuse("one zero", "a cluster without blocks in one dimension", 4, dim3(2, 0, 1));
  refuse("nine blocks", "a larger cluster than the 8 blocks of a portable one", 9, 9);
  refuse("nine blocks in two dimensions", "a larger cluster than the 8 blocks of a portable one", dim3(3, 3, 1), dim3(3, 3, 1));
  refuse("nine blocks, allowed", nullptr, 9, 9, 12, true);
  refuse("sixteen blocks, allowed", "a larger cluster than a GB10 runs", 16, 16, 16, true);
  refuse("sizes whose product is no 32-bit number", "a larger cluster than the 8 blocks of a portable one", dim3(65536, 65535, 65535), dim3(65536, 65535, 65535));
  refuse("no room for the cluster", "a cluster needs emu::blocks_together with at least as many blocks as it has", 4, 4, 3);
  refuse("one block at a time", "a cluster needs emu::blocks_together with at least as many blocks as it has", 2, 2, 1);
  const auto attribute = [](const char* name, const char* words, const std::function<void(cudaLaunchAttribute*)>& set, uint32_t blocks) {
    one(name, words, [=] {
      cudaLaunchAttribute at[2] = {};
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = blocks, at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
      set(at);
      emu::blocks_together(12, region);
      const cudaLaunchConfig_t c = {blocks, 32, 0, nullptr, at, 2};
      cudaLaunchKernelEx(&c, +[](uint32_t n) { if (SIZE != n || !__clusterDimIsSpecified()) emu::stop("another cluster"); META; }, blocks);
    });
  };
  const auto mode = [](int m) { return [m](cudaLaunchAttribute* a) { a[1].id = cudaLaunchAttributePortableClusterSizeMode, a[1].val.portableClusterSizeMode = cudaLaunchAttributePortableClusterMode(m); }; };
  const auto policy = [](int p) { return [p](cudaLaunchAttribute* a) { a[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference, a[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicy(p); }; };
  // Driver 580 of a GB10 refuses the mode for every value, also where the launch would run without it, and before it looks at the size. launches.py has more.
  const char kMode[] = "cudaLaunchAttributePortableClusterSizeMode, which driver 580 of a GB10 refuses with cudaErrorInvalidValue";
  for (int m = 0; m < 4; m++)
    for (uint32_t blocks : {2u, 9u}) attribute(("mode " + std::to_string(m) + ", " + std::to_string(blocks) + " blocks").c_str(), kMode, mode(m), blocks);
  // The size is allowed for one kernel, and until it is taken back.
  static void (*const large)() = [] { if (SIZE != 9) emu::stop("another cluster"); META; };
  static void (*const other)() = [] { META; };
  const auto nine = [](void (*kernel)()) {
    cudaLaunchAttribute at[1] = {};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 9, at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
    emu::blocks_together(9, region);
    const cudaLaunchConfig_t c = {9, 32, 0, nullptr, at, 1};
    cudaLaunchKernelEx(&c, kernel);
  };
  const char kNever[] = "a cluster barrier that some threads of the cluster do not arrive at";
  const char kPortable[] = "a larger cluster than the 8 blocks of a portable one";
  one("nine blocks, allowed for the kernel", nullptr, [=] { emu::non_portable_clusters(large, true); nine(large); nine(large); });
  one("nine blocks, allowed on another host thread", nullptr, [=] { std::thread([] { emu::non_portable_clusters(large, true); }).join(); nine(large); });
  one("nine blocks, allowed for another kernel", kPortable, [=] { emu::non_portable_clusters(other, true); nine(large); });
  one("nine blocks, no longer allowed", kPortable, [=] { emu::non_portable_clusters(large, true); emu::non_portable_clusters(large, false); nine(large); });
  one("the size allowed for no kernel", "emu::non_portable_clusters without a kernel", [] { emu::non_portable_clusters(nullptr, true); });
  one("the size allowed inside a kernel", "emu::non_portable_clusters inside a kernel", [] { pair([] { emu::non_portable_clusters(other, true); }); });
  for (int p = 0; p < 3; p++) attribute("a policy", nullptr, policy(p), 4);
  attribute("no such policy", "a cluster scheduling policy the emulator does not have", policy(3), 4);
  attribute("an attribute that is not there", "a launch attribute the emulator does not have", [](cudaLaunchAttribute* a) { a[1].id = cudaLaunchAttributeLaunchCompletionEvent; }, 4);

  // ---- a preferred cluster dimension: preferred.py has the launches of a GB10 ----
  const auto prefer = [](dim3 grid, dim3 cluster, dim3 preferred, const std::function<void()>& body, uint32_t blocks = 12, uint32_t threads = 32) {
    emu::blocks_together(blocks, region);
    emu::run_grid(grid, threads, cluster, 256, body, false, preferred);
  };
  const char kLost[] = "a preferred cluster of more than 32 blocks: with driver 580 a GB10 can lose the results of blocks or end the launch";
  one("a preferred cluster of 34 blocks", kLost, [=] { prefer(68, 2, 34, [] {}); });
  one("a preferred cluster of 64 blocks in two dimensions", kLost, [=] { prefer(dim3(16, 8, 1), dim3(2, 1, 1), dim3(8, 8, 1), [] {}); });
  one("a preferred cluster whose size is no 32-bit number", kLost, [=] { prefer(dim3(1u << 20, 1u << 15, 1), 1, dim3(1u << 20, 1u << 15, 1), [] {}); });
  one("no room for the preferred cluster", "a cluster needs emu::blocks_together with at least as many blocks as it has", [=] { prefer(8, 2, 4, [] {}, 3); });
  one("no room for it, and it does not fit anyway", nullptr, [=] { prefer(32, 2, 16, [] { if (SIZE != 2) emu::stop("another cluster"); }, 2); });
  one("the function is asked once for each part", nullptr, [=] {
    std::vector<uint32_t> asked(4), runs(32);
    emu::choose_clusters([&](uint3 at) { asked.at(at.x + 2 * at.y)++; return at.x != at.y; });
    prefer(dim3(8, 4, 1), dim3(2, 1, 1), dim3(4, 2, 1), [&] {
      const bool preferred = blockIdx.x / 4 != blockIdx.y / 2;
      if (SIZE != (preferred ? 8u : 2u)) emu::stop("not what the function said");
      for (int i = 0; i < 3; i++) META;
      if (T == 0) runs[blockIdx.x + 8 * blockIdx.y]++;
    }, 16);
    expect(asked == std::vector<uint32_t>(4, 1) && runs == std::vector<uint32_t>(32, 1), "a part or a block that did not come once");
  });
  one("the function is not asked where the size does not fit", nullptr, [=] {
    emu::choose_clusters([](uint3) -> bool { emu::stop("asked"); });
    prefer(32, 2, 16, [] { META; });
    prefer(8, 4, 4, [] { META; });
    run(8, 2, [] { META; });
  });
  one("without a function again", nullptr, [=] {
    emu::choose_clusters([](uint3) { return false; });
    emu::choose_clusters({});
    prefer(8, 2, 4, [] { if (SIZE != 4) emu::stop("another cluster"); });
  });
  one("regular clusters of one block", nullptr, [=] {
    emu::choose_clusters([](uint3 at) { return at.x == 1; });
    prefer(12, 1, 4, [] {
      if (SIZE != (blockIdx.x / 4 == 1 ? 4u : 1u)) emu::stop("another cluster");
      smem[T] = T;
      META;
      if (smem[31 - T] != 31 - T) emu::stop("the barrier did not hold");
      __syncthreads();
      META;
    }, 8);
  });
  one("a regular cluster whose barrier never completes", kNever, [=] {
    emu::choose_clusters([](uint3) { return false; });
    prefer(4, 2, 4, [] { if (blockIdx.x == 2 && T < 32) __syncthreads(); META; if (blockIdx.x == 2 && T >= 32) __syncthreads(); }, 12, 64);
  });
  one("an address in the next regular cluster", "__cluster_map_shared_rank to a block that the cluster does not have", [=] {
    emu::choose_clusters([](uint3) { return false; });
    prefer(4, 2, 4, [] { __cluster_map_shared_rank(smem, 2); });
  });
  one("the function for clusters set inside a kernel", "emu::choose_clusters inside a kernel", [] { pair([] { emu::choose_clusters({}); }); });

  // ---- calls that must stop ----
  const auto stops = [](const char* name, const char* words, const std::function<void()>& body, uint32_t threads = 32) { one(name, words, [=] { pair(body, threads); }); };
  stops("a rank past the cluster", "__cluster_map_shared_rank to a block that the cluster does not have", [] { __cluster_map_shared_rank(smem, 2); });
  stops("a rank of a global address", "__cluster_query_shared_rank of an address outside shared memory", [] { static uint32_t global; __cluster_query_shared_rank(&global); });
  stops("a null address", "__cluster_map_shared_rank of an address outside shared memory", [] { __cluster_map_shared_rank(nullptr, 0); });
  stops("a multicast of a local address", "__cluster_map_shared_multicast of an address outside shared memory", [] { uint32_t local = 0; __cluster_map_shared_multicast(&local, 1); });
  stops("a multicast past the cluster", "a multicast to a block that the cluster does not have", [] { emu::cluster_multicast_target(__cluster_map_shared_multicast(smem, 7), 0); });
  stops("no address of a multicast", "not an address of __cluster_map_shared_multicast", [] { emu::cluster_multicast_target(make_uint2(16, 1), 0); });
  stops("a wait alone", "__cluster_barrier_wait without __cluster_barrier_arrive before it", [] { __cluster_barrier_wait(); });
  stops("two waits", "__cluster_barrier_wait without __cluster_barrier_arrive before it", [] { META; __cluster_barrier_wait(); });
  stops("two arrivals", "__cluster_barrier_arrive again before __cluster_barrier_wait", [] { __cluster_barrier_arrive(); __cluster_barrier_arrive_relaxed(); });
  stops("a warp that waits for the block instead", kNever, [] { if (RANK == 0 && T < 32) __syncthreads(); META; if (RANK == 0 && T >= 32) __syncthreads(); }, 64);
  stops("the same, and the other block has ended", kNever, [] { if (RANK) return; if (T < 32) __syncthreads(); META; if (T >= 32) __syncthreads(); }, 64);
  one("the same in a cluster of one", kNever, [] {
    emu::run_grid(1, 64, 256, [] { if (T < 32) __syncthreads(); META; if (T >= 32) __syncthreads(); });
  });
  stops("half a warp at the barrier", "a warp instruction this lane does not take part in", [] { if (T < 16) META; else __syncthreads(); });
  stops("lanes at an arrival and at a shuffle", "the lanes of a warp are at different instructions", [] { if (T < 16) META; else __shfl_xor_sync(0xFFFFFFFFu, T, 1); });
  stops("lanes at an arrival and at a wait", "the lanes of a warp are at different instructions", [] {
    __cluster_barrier_arrive();
    if (T == 3) __cluster_barrier_wait(), __cluster_barrier_arrive();
    else __shfl_xor_sync(0xFFFFFFFFu, T, 1);
  });
  stops("a write to a block that has ended", "a write to the shared memory of a block that had ended", [] {
    META;
    if (RANK) { for (int i = 0; i < 400; i++) __threadfence(); if (T == 0) at_rank(smem, 0)[1] = 1; }
  });
  stops("a write past the memory of another block", "a write past the", [] { META; if (RANK && T == 0) at_rank(smem, 0)[64 + 3] = 1; META; });
  one("a wait for a word that never comes", "no block of the launch ended within the limit of turns", [] {
    run(2, 2, [] { if (T == 0) smem[0] = 0; META; if (T == 0) one_lane_spins(smem); META; }, 32, 2, 2000);
  });
  one("a place on the host", "a cluster function outside a running lane", [] { __clusterDim(); });
  one("a pointer on the host", "a cluster function outside a running lane", [] { __isClusterShared(smem); });
  one("an arrival on the host", "a warp instruction outside a running lane", [] { __cluster_barrier_arrive(); });
  one("a wait on the host", "a warp instruction outside a running lane", [] { __cluster_barrier_wait(); });
  one("a fence on the host", "a fence outside a running fiber", [] { __threadfence_cluster(); });
  one("the choice of a block that is not there", "the function of emu::choose_turns chose a block that is not there", [] { emu::choose_turns([](uint32_t n) { return n; }); pair([] { META; }); });
  one("the choice inside a kernel", "emu::choose_turns inside a kernel", [] { pair([] { emu::choose_turns({}); }); });
  return told();
}
