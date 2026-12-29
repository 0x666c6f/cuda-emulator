// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdlib>
#include "cuda_builtins.h"
#include "ptx_traps.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const unsigned k = std::strtoul(argv[1], nullptr, 10);
  uint32_t a = k + 1, b = 0xff80u, word = 0;
  uint64_t x = 1, y = 2, wide = 0;
  const uint32_t p = k & 1 ? 1 : 256, n = k & 1 ? 0x80000007u : 7;
  switch (k / 2) {
    case 0:
      asm volatile("bfi.b32 %0,%1,%2,%3,%4;" : "=r"(word) : "r"(a), "r"(b), "r"(p), "r"(n));
      break;
    case 1:
      asm volatile("bfi.b64 %0,%1,%2,%3,%4;" : "=l"(wide) : "l"(x), "l"(y), "r"(p), "r"(n));
      break;
    case 2:
      asm volatile("bfe.s32 %0,%1,%2,%3;" : "=r"(word) : "r"(a), "r"(p), "r"(n));
      break;
    case 3:
      asm volatile("bfe.u32 %0,%1,%2,%3;" : "=r"(word) : "r"(a), "r"(p), "r"(n));
      break;
    case 4:
      asm volatile("bfe.s64 %0,%1,%2,%3;" : "=l"(wide) : "l"(x), "r"(p), "r"(n));
      break;
    case 5:
      asm volatile("bfe.u64 %0,%1,%2,%3;" : "=l"(wide) : "l"(x), "r"(p), "r"(n));
      break;
    case 6:
      asm volatile("fns.b32 %0,%1,%2,1;" : "=r"(word) : "r"(a), "r"(k == 12 ? 32u : ~0u));
      break;
    default:
      return 2;
  }
  return (word == 0 && wide == 0) ? 0 : 1;
}
