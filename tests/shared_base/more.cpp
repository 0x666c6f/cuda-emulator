// SPDX-License-Identifier: Apache-2.0
// more.cpp: the five variables of tests/gb10_replay/cvta/kernel.cu at the places that a GB10 gave them, and every other reader of such a number.
// more.cpp N: the N-th wrong use, which must stop. The last one is no wrong use.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "launch_ex.h"
#include "bulk.h"
#include "ptx_inline.h"
alignas(128) static thread_local unsigned char region[2048 + 4096];
static unsigned char on_host[64];
#define SAY(v) emu::shared_variable(v, sizeof(v), __alignof__(v))
#define NEED(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(2); } } while (0)
#define N(p) __cvta_generic_to_shared(p)
#define BACK(n) __cvta_shared_to_generic(n)

struct Mixed { char tag; double value; short tail; };
static void layout() {
  __shared__ unsigned char some_bytes[77];
  __shared__ int words[33];
  __shared__ double doubles[19];
  __shared__ float4 vectors[11];
  __shared__ Mixed structs[7];
  SAY(some_bytes), SAY(words), SAY(doubles), SAY(vectors), SAY(structs);
  NEED(N(some_bytes) == 0x400 && N(words) == 0x450 && N(doubles) == 0x4d8 && N(vectors) == 0x570 && N(structs) == 0x620 && N(region) == 0x6d0);  // gb10-369
  NEED(N(some_bytes + 76) == 0x44c && N(&structs[6].tail) == 0x620 + 6 * 24 + 16 && BACK(0x4d8 + 8 * 18) == doubles + 18 && BACK(0x6d0 + 100) == region + 100);
  NEED(N(region + emu::B.sm_size) == 0x6d0 + 1000);
}

// Inline instructions take the number in 32 bits, or whole when the source gives it to them. In a cluster too, and behind variables of the kernel.
static void instructions() {
  namespace ptx = emu::ptx;
  const uint32_t rank = blockIdx.x % 2, t = threadIdx.x, start = (rank << 24) + 1024 + 80;
  uint8_t* const p = region + 16 * (t % 32);
  const uint64_t n = N(p);
  NEED(n == start + 16 * (t % 32) && ptx::shared(uint32_t(n), 16) == p && ptx::copy_dst(ptx::SharedInput{uint32_t(n), n}, 16) == p);
  NEED((ptx::address<ptx::Query::to_specific, ptx::Space::cta>("cvta", uintptr_t(p)) == n && ptx::address<ptx::Query::to_generic, ptx::Space::cta>("cvta", n) == uintptr_t(p)));
  void* const there = __cluster_map_shared_rank(p, rank ^ 1);
  NEED(N(there) == ((n & 0xFFFFFF) | uint64_t(rank ^ 1) << 24) && BACK(N(there)) == there && (ptx::address<ptx::Query::to_generic, ptx::Space::cluster>("cvta", N(there)) == uintptr_t(there)));
  const uint2 both = __cluster_map_shared_multicast(p, 3);
  NEED(both.x == n && emu::cluster_multicast_target(both, rank ^ 1) == there);
  if (t == 0) {
    uint64_t* const word = (uint64_t*)region;
    emu::mbarrier_init(word, 1);
    NEED(ptx::mbar_word(ptx::SharedInput{start, start}, "mbarrier") == word && ptx::mbar_word(uint64_t(uintptr_t(word)), "mbarrier") == word && emu::bulk::window(start + 16, 16, true, "bulk") == region + 16);
    emu::mbarrier_inval(word);
  }
  __cluster_barrier_arrive(), __cluster_barrier_wait();
}

static void wrong(int which) {
  __shared__ __align__(16) unsigned char variable[80], unsaid[8];
  int local = 0;
  SAY(variable);
  if (which == 10) SAY(unsaid);
  if (threadIdx.x) return;
  volatile uint64_t n = 0;
  void* volatile p = nullptr;
  switch (which) {
    case 0: n = N(on_host); break;
    case 1: n = N(&local); break;
    case 2: n = N(unsaid); break;
    case 3: n = N(region + 257); break;
    case 4: p = BACK(uint64_t(uintptr_t(region))); break;   // the address of the host
    case 5: p = BACK(1023); break;
    case 6: p = BACK((1 << 24) + 1104); break;              // a block that the cluster does not have
    case 7: p = BACK(1104 + 257); break;
    case 8: p = __cvta_global_to_generic(N(region)); break;
    case 9: p = BACK(N(region) + (uint64_t(1) << 32)); break;
    case 11: p = emu::ptx::shared(uint32_t(uintptr_t(region)), 16); break;
    case 12: emu::device_shared_addresses(false); break;
    case 13: emu::shared_variable(variable, 40, 16); break;
    case 14: emu::shared_variable(region, 16, 16); break;
    case 15: n = N(nullptr); break;
    default: p = BACK(N(region + 256)), n = N(variable + 79); break;
  }
}

int main(int argc, char** argv) {
  const auto ready = [] { emu::shared_region(region, sizeof region); };
  ready();
  if (argc > 1) {
    emu::device_shared_addresses(true, 80);
    emu::run_grid(1, 32, 256, [&] { wrong(atoi(argv[1])); });
    return 0;
  }
  emu::blocks_together(3, ready);
  emu::device_shared_addresses(true, 0x6d0 - 0x400);
  emu::run_grid(6, 96, 1000, layout);
  emu::device_shared_addresses(true, 80);
  emu::blocks_together(4, ready);
  cudaLaunchConfig_t config = {};
  config.gridDim = 6, config.blockDim = 64, config.dynamicSmemBytes = 1000;
  cudaLaunchAttribute cluster = {};
  cluster.id = cudaLaunchAttributeClusterDimension, cluster.val.clusterDim.x = 2, cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
  config.attrs = &cluster, config.numAttrs = 1;
  NEED(cudaLaunchKernelEx(&config, instructions) == cudaSuccess);
  // Off again, a number is the host's address as before.
  emu::blocks_together(1);
  emu::device_shared_addresses(false);
  emu::run_grid(1, 32, 256, [] { NEED(N(region) == uintptr_t(region) && BACK(N(region + 5)) == region + 5); });
  puts("exact");
}
