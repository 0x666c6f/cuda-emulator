// SPDX-License-Identifier: Apache-2.0
// Emulator-only contract tests. Never launch an invalid barrier on a device.
#include <cstdint>
#include <cstdlib>
#include "cuda_builtins.h"
#include "ptx_traps.h"

using U = uint32_t;
using L = uint64_t;
alignas(128) thread_local L scratch[512 + 4];

void bad(int n) {
  L* p = scratch;
  U addr = uint32_t(__cvta_generic_to_shared(p));
  U parity = 2;
  U out = 0;
  if (n == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 0;" :: "r"(addr) : "memory");
  } else if (n == 1) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1048576;" :: "r"(addr) : "memory");
  } else if (n == 2) {
    asm volatile("mbarrier.init.shared.b64 [%0], 2;" :: "r"(addr + 4) : "memory");
  } else if (n == 3) {
    asm volatile("mbarrier.init.shared.b64 [%0], 2;" :: "r"(addr + 64) : "memory");
  } else if (n == 4) {
    asm volatile("mbarrier.init.b64 [%0], 2;" :: "l"(p + 8) : "memory");
  } else if (n == 5) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(addr) : "memory");
  } else {
    asm volatile("mbarrier.init.b64 [%0], 2;" :: "l"(p) : "memory");
    if (n == 6) {
      asm volatile("mbarrier.arrive.shared.b64 _, [%0], 3;" :: "r"(addr) : "memory");
    } else if (n == 7) {
      asm volatile("mbarrier.arrive.noComplete.shared.b64 _, [%0], 2;" :: "r"(addr) : "memory");
    } else if (n == 8) {
      asm volatile("mbarrier.arrive_drop.b64 _, [%0], 2;" :: "l"(p) : "memory");
    } else if (n == 9) {
      asm volatile("mbarrier.arrive.b64 _, [%0], 0;" :: "l"(p) : "memory");
    } else if (n == 10) {
      asm volatile("{ .reg .pred q;"
                   "mbarrier.test_wait.parity.b64 q, [%1], %2;"
                   "selp.b32 %0, 1, 0, q; }"
                   : "=r"(out) : "l"(p), "r"(parity) : "memory");
    } else if (n == 11) {
      asm volatile("mbarrier.init.b64 [%0], 1;" :: "l"(p + 1) : "memory");
      asm volatile("{ .reg .pred q; .reg .b64 s;"
                   "mbarrier.arrive.b64 s, [%1];"
                   "mbarrier.try_wait.b64 q, [%2], s;"
                   "selp.b32 %0, 1, 0, q; }"
                   : "=r"(out) : "l"(p), "l"(p + 1) : "memory");
    } else if (n == 12) {
      asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(addr) : "memory");
      asm volatile("mbarrier.arrive.b64 _, [%0];" :: "l"(p) : "memory");
    } else if (n == 13) {
      asm volatile("mbarrier.arrive_drop.noComplete.b64 _, [%0], 1;" :: "l"(p) : "memory");
      asm volatile("mbarrier.arrive_drop.b64 _, [%0];" :: "l"(p) : "memory");
    } else if (n == 14) {
      asm volatile("mbarrier.arrive.b64 _, [%0], 2;" :: "l"(p) : "memory");
      asm volatile("mbarrier.arrive.b64 _, [%0];" :: "l"(p) : "memory");
    } else if (n == 15) {
      asm volatile("mbarrier.init.shared.b64 [%0], 2;" :: "r"(addr) : "memory");
    } else if (n == 16 || n == 17) {
      // No more ordinary arrivals are allowed until the bytes land.
      asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], 16;" :: "r"(addr) : "memory");
      asm volatile("mbarrier.arrive.noComplete.shared.b64 _, [%0], 2;" :: "r"(addr) : "memory");
      if (n == 16) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
      } else {
        asm volatile("mbarrier.arrive_drop.noComplete.shared.b64 _, [%0], 1;" :: "r"(addr) : "memory");
      }
    } else if (n >= 18 && n <= 21) {
      // External states must still reject zero counts, an excessive
      // count, a completed phase, and any extra arrival with bytes due.
      if (n == 21) {
        asm volatile("mbarrier.expect_tx.shared.b64 [%0], 16;" :: "r"(addr) : "memory");
        asm volatile("mbarrier.arrive.shared.b64 _, [%0], 2;" :: "r"(addr) : "memory");
      }
      const U count = n == 18 ? 0u : n == 19 ? 3u : n == 20 ? 2u : 1u;
      L state;
      asm volatile("mbarrier.arrive.noComplete.shared.b64 %0, [%1], %2;"
                   : "=l"(state) : "r"(addr), "r"(count) : "memory");
      (void)state;
    }
  }
  (void)out;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  emu::shared_region(scratch, sizeof(scratch));
  const int n = std::atoi(argv[1]);
  emu::run_grid(dim3(1), dim3(32), 32, [&] { if (threadIdx.x == 0) bad(n); });
  return 0;
}
