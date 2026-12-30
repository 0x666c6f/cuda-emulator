// SPDX-License-Identifier: Apache-2.0
// Emulator only. No invalid address is sent to the device.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"

using U = uint32_t;
using H = uint16_t;
using L = uint64_t;
alignas(128) static thread_local U storage[16 + 1024];
alignas(128) static U data[16];
static U fail_if_run() { std::_Exit(71); }

#define MODE(name) (!strcmp(argv[1], name))
#define V2(ptr) asm volatile("atom.global.add.v2.f32 {%0,%1},[%2],{%3,%4};" : "=r"(a), "=r"(b) \
                             : "l"(ptr), "r"(u), "r"(v) : "memory")

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::shared_region(storage, sizeof(storage));
  emu::weights(reinterpret_cast<const char*>(data) + 15, 2);
  if (MODE("host")) {
    U a,b,u=0,v=0;
    V2(data);
  }
  if (MODE("peer")) {
    emu::blocks_together(2, [] { emu::shared_region(storage, sizeof(storage)); });
    emu::run_grid(2, 32, 2, 64, [] {
      U a, b, u = 0, v = 0;
      void* peer = __cluster_map_shared_rank(storage, __clusterRelativeBlockRank() ^ 1);
      __cluster_barrier_arrive();
      __cluster_barrier_wait();
      V2(peer);
      __cluster_barrier_arrive();
      __cluster_barrier_wait();
    });
    return 7;
  }
  emu::run_grid(1, 32, 64, [&] {
    if (threadIdx.x) return;
    U a, b, u = 0x3f800000u, v = 0xbf800000u;
    H lo = 1, hi;
    U addr = U(__cvta_generic_to_shared(storage));
    if (MODE("outside")) asm("atom.shared.add.noftz.f16 %0,[%1],%2;" : "=h"(hi) : "r"(addr + 64), "h"(lo));
    if (MODE("limited")) asm("atom.add.noftz.f16x2 %0,[%1],%2;" : "=r"(a) : "l"(storage + 16), "r"(u));
    if (MODE("space")) V2(storage);
    if (MODE("vector")) asm("atom.add.v2.f32 {%0,%1},[%2],{%3,%4};" : "=r"(a), "=r"(b) : "l"(storage), "r"(u), "r"(v));
    if (MODE("align")) V2(data + 1);
    if (MODE("zero")) V2(L(0));
    if (MODE("stack")) {
      alignas(8) U local[2] = {};
      V2(local);
    }
    if (MODE("left")) V2(data + 2);
    if (MODE("right")) V2(data + 4);
    if (MODE("bound")) {
      emu::ptx::Region r(emu::ptx::Space::global, data, 4);
      V2(data);
    }
    if (MODE("param")) {
      emu::ptx::Region r(emu::ptx::Space::parameter, data, 8);
      V2(data);
    }
    if (MODE("width")) asm("atom.add.noftz.bf16 %0,[%1],%2;" : "=r"(a) : "l"(data), "r"(u));
    if (MODE("source")) asm("atom.add.noftz.bf16 %0,[%1],%2;" : "=h"(hi) : "l"(data), "r"(u));
    if (MODE("address")) asm("red.shared.add.f32 [%0],%1;" : : "l"(storage), "r"(v));
    if (MODE("order")) asm("red.release.sys.global.add.f32 [%0],%1;" : : "l"(data), "r"(u));
    if (MODE("red")) asm("red.global.add.f32 %0,[%1],%2;" : "=r"(a) : "l"(data), "r"(v));
    if (MODE("pair")) asm("atom.add.v2.f32 {%0},[%1],{%2,%3};" : "=r"(a) : "l"(data), "r"(u), "r"(v));
    if (MODE("repeat")) asm("atom.add.v2.f32 {%0,%0},[%1],{%2,%3};" : "=r"(a) : "l"(data), "r"(u), "r"(v));
    if (MODE("late")) asm("atom.add.f32 %0,[%1],%2; red.shared.add.f16 [%3],%4;"
                          : "=r"(a) : "l"(data), "r"(fail_if_run()), "r"(addr), "h"(lo) : "memory");
    if (MODE("edges")) {
      V2(data);
      if (a || b || data[0] != u || data[1] != v) std::_Exit(90);
      V2(data + 6);
      if (a || b || data[6] != u || data[7] != v) std::_Exit(91);
    }
  });
  return MODE("edges") ? 0 : 7;
}
