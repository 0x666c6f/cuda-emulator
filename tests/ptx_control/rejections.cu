// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
#include "cuda_builtins.h"
#include "ptx_traps.h"

using U = uint32_t;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* key = argv[1];
  alignas(128) static thread_local U storage[4096];
  alignas(128) static thread_local U input[256];
  emu::shared_region(storage, sizeof(storage));
  emu::one_block_barrier(true);
  emu::run_grid(1, 64, 1024, [&] {
    const U lane = threadIdx.x, addr = U(__cvta_generic_to_shared(storage + 4*lane));
    const U* src = input + 4*lane;
    if (!strcmp(key, "id"))
      asm volatile("barrier.sync 16;" : : : "memory");
    if (!strcmp(key, "count"))
      asm volatile("barrier.cta.sync 2,32;" : : : "memory");
    if (!strcmp(key, "zero"))
      asm volatile("bar.sync 0,0;" : : : "memory");
    if (!strcmp(key, "mismatch"))
      asm volatile("bar.cta.sync %0;" : : "r"(lane / 32) : "memory");
    if (!strcmp(key, "sites")) {
      if (lane < 32)
        asm volatile("barrier.sync 5;" : : : "memory");
      else
        asm volatile("barrier.sync 5;" : : : "memory");
    }
    if (!strcmp(key, "arrive"))
      asm volatile("barrier.arrive 2,64;" : : : "memory");
    if (!strcmp(key, "value")) {
      U y;
      asm volatile("bar.red.popc.u32 %0,0,%1;" : "=r"(y) : "r"(lane));
    }
    if (!strcmp(key, "result")) {
      U y;
      asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0; bar.red.and.pred %0,0,p; }" : "=r"(y) : "r"(lane));
    }
    if (!strcmp(key, "miss"))
      asm volatile("cp.async.ca.shared.global [%0],[%1],4;" : : "r"(addr), "l"(src));
    if (!strcmp(key, "arity"))
      asm volatile("cp.async.wait_all 1;" : : : "memory");
    if (!strcmp(key, "width"))
      asm volatile("cp.async.cg.shared::cta.global [%0],[%1],8;" : : "r"(addr), "l"(src));
    if (!strcmp(key, "uninit"))
      asm volatile("{ .reg .pred p; cp.async.ca.shared.global [%0],[%1],16,p; }" : : "r"(addr), "l"(src));
    if (!strcmp(key, "overflow"))
      asm volatile("cp.async.ca.shared.global.L2::64B [%0],[%1],8,9;" : : "r"(addr), "l"(src));
    if (!strcmp(key, "policy")) {
      U y;
      asm volatile("ld.global.L2::cache_hint.b32 %0,[%1],%2;" : "=r"(y) : "l"(src), "l"(1ull));
    }
    if (!strcmp(key, "valid")) {
      asm volatile("bar.sync 1;" : : : "memory");
      asm volatile("barrier.cta.sync.aligned 15,64;" : : : "memory");
      asm volatile("cp.async.wait_all;" : : : "memory");
    }
  });
  return 0;
}
