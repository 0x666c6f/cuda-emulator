// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifndef WITHOUT_CLUSTER
#define CUDA_EMU_ENABLE_CLUSTER
#endif
#include "cuda_builtins.h"
#include "ptx_traps.h"

using U = uint32_t;
using L = unsigned long long;
alignas(128) thread_local U storage[1040];
alignas(16) static U a[32], b[32], c[32];
#define MODE(s) (!strcmp(argv[1], s))

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  L x = 0;
  if (MODE("host")) asm volatile("cvta.to.global.u64 %0,%1;" : "=l"(x) : "l"(a));
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(1, 32, 64, [&] {
    using emu::ptx::Region;
    using emu::ptx::Space;
    Region ga(Space::global, a, sizeof(a));
    Region cb(Space::constant, b, sizeof(b), 16);
    L out = 0;
    U word = 0;
    U local[2] = {};
    Region pc(Space::parameter, c, 6, 32);
    if (MODE("constant-load")) asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(word) : "l"(b));
    if (MODE("param-extent")) asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(word) : "l"(c + 1));
    if (MODE("param-store")) asm volatile("st.global.wb.u32 [%0],%1;" :: "l"(c), "r"(0u));
    if (MODE("constant-copy"))
      asm volatile("cp.async.ca.shared.global [%0],[%1],4;" :: "r"(1024u), "l"(b));
    if (MODE("constant-prefetch")) asm volatile("prefetch.global.L2 [%0];" :: "l"(b));
    if (MODE("param-atomic")) {
      using Q = unsigned __int128;
      Q prev;
      asm volatile("atom.global.exch.b128 %0,[%1],%2;" : "=q"(prev) : "l"(c), "q"(Q(0)));
    }
    if (MODE("collision")) { Region bad(Space::local, a + 1, 4, 17); }
    if (MODE("overlap")) { Region bad(Space::constant, local, 4, 15); }
    if (MODE("shadow")) { Region bad(Space::global, storage, 4); }
    if (MODE("wrap")) { Region bad(Space::local, local, 4, UINT64_MAX - 2); }
    if (MODE("after")) { Region temp(Space::local, local, sizeof(local), 64); }
    if (MODE("after")) asm volatile("cvta.to.local.u64 %0,%1;" : "=l"(out) : "l"(local));
    if (MODE("shared")) asm volatile("cvta.to.global.u64 %0,%1;" : "=l"(out) : "l"(storage));
    if (MODE("constant")) asm volatile("cvta.to.global.u64 %0,%1;" : "=l"(out) : "l"(b));
    if (MODE("not-entry")) asm volatile("cvta.to.param.u64 %0,%1;" : "=l"(out) : "l"(a));
    if (MODE("missing")) asm volatile("cvta.param.u64 %0,%1;" : "=l"(out) : "l"(0ull));
    if (MODE("overflow")) asm volatile("cvta.const.u64 %0,%1;" : "=l"(out) : "l"(144ull));
    if (MODE("gap")) asm volatile("cvta.const.u64 %0,%1;" : "=l"(out) : "l"(15ull));
    if (MODE("low")) asm volatile("cvta.shared.u64 %0,%1;" : "=l"(out) : "l"(1023ull));
    if (MODE("high")) asm volatile("cvta.shared.u64 %0,%1;" : "=l"(out) : "l"(1088ull));
    if (MODE("wide")) asm volatile("cvta.shared::cluster.u64 %0,%1;" : "=l"(out) : "l"(0x100000400ull));
    if (MODE("outside")) asm volatile("mapa.u64 %0,%1,%2;" : "=l"(out) : "l"(storage), "r"(1u));
    if (MODE("outside32")) asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(word) : "r"(1024u), "r"(3u));
    if (MODE("not-shared")) asm volatile("getctarank.u64 %0,%1;" : "=r"(word) : "l"(a));
    if (MODE("guard")) asm volatile("getctarank.u64 %0,%1;" : "=r"(word) : "l"(storage + 16));
    if (MODE("no-cluster")) asm volatile("getctarank.u64 %0,%1;" : "=r"(word) : "l"(storage));
    if (MODE("unbound"))
      asm volatile("{ .reg .pred p; isspacep.global p,%1; selp.u32 %0,1,0,p; }" : "=r"(word) : "l"(local));
    if (MODE("bad-reg")) asm volatile("cvta.to.local.u64 %0,%1;" : "=l"(out) : "r"(0u));
    if (MODE("bad-suffix")) asm volatile("isspacep.cluster %0,%1;" : "=r"(word) : "l"(storage));
    if (MODE("bad-mode")) asm volatile("cvta.local.u32 %0,%1;" : "=r"(word) : "r"(0u));
    if (MODE("generic32")) asm volatile("mapa.u32 %0,%1,%2;" : "=r"(word) : "r"(0u), "r"(0u));
    if (MODE("bad-count")) asm volatile("mapa.u64 %0,%1;" : "=l"(out) : "l"(storage));
  });
  return 3;
}
