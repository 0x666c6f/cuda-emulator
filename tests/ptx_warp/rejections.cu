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
  emu::shared_region(storage, sizeof(storage));
  U success = 0;
  emu::run_grid(1, 32, 0, [&] {
    U x = threadIdx.x, y = 0;
    if (!strcmp(key, "u32")) {
      asm volatile("shfl.sync.idx.b32 %0,%1,0,%2,%3;" : "=r"(y) : "r"(x + 7), "n"(31u), "n"(0xffffffffu));
      success += y == 7;
    }
    if (!strcmp(key, "no-member"))
      asm volatile("redux.sync.add.u32 %0,%1,0;" : "=r"(y) : "r"(x));
    if (!strcmp(key, "empty"))
      asm volatile("bar.warp.sync 0;" : : : "memory");
    if (!strcmp(key, "missing"))
      asm volatile("shfl.sync.idx.b32 %0,%1,31,31,%2;" : "=r"(y) : "r"(x), "r"(1u << x));
    if (!strcmp(key, "site")) {
      if (x == 0)
        asm volatile("match.any.sync.b32 %0,%1,0xffffffff;" : "=r"(y) : "r"(x));
      else
        asm volatile("match.any.sync.b32 %0,%1,0xffffffff;" : "=r"(y) : "r"(x));
    }
    if (!strcmp(key, "absent") && x != 0)
      asm volatile("redux.sync.xor.b32 %0,%1,0xffffffff;" : "=r"(y) : "r"(x));
    if (!strcmp(key, "active") && (x & 1u))
      asm volatile("activemask.b32 %0;" : "=r"(y));
    if (!strcmp(key, "sm"))
      asm volatile("mov.u32 %0,%%unknown_sreg;" : "=r"(y));
    if (!strcmp(key, "unwritten"))
      asm volatile("{ .reg .pred p; vote.sync.ballot.b32 %0,p,0xffffffff; }" : "=r"(y));
    if (!strcmp(key, "dest"))
      asm volatile("{ .reg .pred p; match.any.sync.b32 %0|p,%1,0xffffffff; }" : "=r"(y) : "r"(x));
    if (!strcmp(key, "wrong"))
      asm volatile("match.all.sync.b64 %0,%1,0xffffffff;" : "=r"(y) : "r"(x));
    if (!strcmp(key, "missing-mask"))
      asm volatile("shfl.sync.bfly.b32 %0,%1,0,31;" : "=r"(y) : "r"(x));
    if (!strcmp(key, "select"))
      asm volatile("selp.u32 %0,1,0,%1;" : "=r"(y) : "r"(x));
    if (!strcmp(key, "bound"))
      asm volatile("bar.warp.sync 4294967296;" : : : "memory");
    if (!strcmp(key, "redux")) {
      float v;
      asm volatile("redux.sync.min.f32 %0,%1,0xffffffff;" : "=f"(v) : "f"(1.0f));
    }
  });
  return success == 32 ? 0 : 1;
}
