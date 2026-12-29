// SPDX-License-Identifier: Apache-2.0
// Emulator only. No invalid address is sent to the device.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cuda_builtins.h"
#include "ptx_traps.h"

using Q = unsigned __int128;
using U = uint32_t;
using L = uint64_t;
alignas(128) static thread_local Q storage[1024];
alignas(128) static Q data[4];
static Q should_not_run() { std::_Exit(71); }

#define MODE(name) (!strcmp(argv[1], name))
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::shared_region(storage, sizeof(storage));
  emu::weights(reinterpret_cast<const char*>(data) + 31, 2);
  if (MODE("host")) {
    Q old;
    asm volatile("atom.exch.b128 %0,[%1],%2;" : "=q"(old) : "l"(data), "q"(Q(1)));
  }
  emu::run_grid(1, 32, 64, [&] {
    if (threadIdx.x) return;
    Q a = 1, b = 2, c;
    L x = 1;
    U addr = U(__cvta_generic_to_shared(storage));
    if (MODE("outside")) asm("atom.shared.cas.b128 %0,[%1],%2,%3;" : "=q"(c) : "r"(addr + 64), "q"(a), "q"(b));
    if (MODE("limited")) asm("atom.cas.b128 %0,[%1],%2,%3;" : "=q"(c) : "l"(storage + 4), "q"(a), "q"(b));
    if (MODE("wrong-space")) asm("atom.global.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(storage), "q"(a));
    if (MODE("align")) asm("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(uintptr_t(data) + 8), "q"(a));
    if (MODE("align-shared")) asm("atom.shared.exch.b128 %0,[%1],%2;" : "=q"(c) : "r"(addr + 8), "q"(a));
    if (MODE("zero")) asm("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(L(0)), "q"(a));
    if (MODE("low")) asm("atom.cas.b128 %0,[%1],%2,%3;" : "=q"(c) : "l"(data + 1), "q"(a), "q"(b));
    if (MODE("high")) asm("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(data + 2), "q"(a));
    if (MODE("width")) asm("atom.cas.b128 %0,[%1],%2,%3;" : "=l"(x) : "l"(data), "q"(a), "q"(b));
    if (MODE("source")) asm("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(data), "l"(x));
    if (MODE("address")) asm("atom.shared.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(storage), "q"(a));
    if (MODE("order")) asm("atom.acquire.sys.global.cas.b128 %0,[%1],%2,%3;" : "=q"(c) : "l"(data), "q"(a), "q"(b));
    if (MODE("dsm")) asm("atom.cluster.shared::cluster.exch.b128 %0,[%1],%2;" : "=q"(c) : "r"(addr), "q"(a));
    if (MODE("arity")) asm("atom.cas.b128 %0,[%1],%2;" : "=q"(c) : "l"(data), "q"(a));
    if (MODE("pair")) asm("mov.b128 %0,{%1};" : "=q"(c) : "l"(x));
    if (MODE("repeat")) asm("mov.b128 {%0,%0},%1;" : "=l"(x) : "q"(a));
    if (MODE("late")) asm("atom.exch.b128 %0,[%1],%2; atom.add.b128 %0,[%1],%2;"
                          : "=q"(c) : "l"(data), "q"(should_not_run()) : "memory");
    if (MODE("edges")) {
      asm volatile("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(data), "q"(a) : "memory");
      if (c || data[0] != 1) std::_Exit(90);
      asm volatile("atom.exch.b128 %0,[%1],%2;" : "=q"(c) : "l"(data + 3), "q"(b) : "memory");
      if (c || data[3] != 2) std::_Exit(91);
    }
  });
  return MODE("edges") ? 0 : 7;
}
