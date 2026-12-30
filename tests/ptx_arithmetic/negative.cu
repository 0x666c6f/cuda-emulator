// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
#include "cuda_builtins.h"
#include "device_math.h"
#include "ptx_traps.h"
#if !defined(fma) || !defined(sqrt)
#error "PTX pass lost device math names"
#endif

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* key = argv[1];
  float r, a = 1.0f, b = 2.0f;
  double out;
  uint64_t bits = 0xfff0000000000001ull;
  double x, y;
  memcpy(&x, &bits, 8);
  bits = 0x7ff8000000000002ull;
  memcpy(&y, &bits, 8);
  if (!strcmp(key, "mixed")) {
    asm volatile("sqrt.rn.f32 %0,%1;" : "=f"(r) : "f"(4.0f));
    asm volatile("fma.rn.f64 %0,%1,%2,%3;" : "=d"(out) : "d"(3.0), "d"(2.0), "d"(1.0));
    return r == 2 && out == 7 && sqrtf(4.0f) == 2 && fmaf(3.0f, 2.0f, 1.0f) == 7 ? 0 : 4;
  }
  if (!strcmp(key, "add"))
    asm volatile("add.rn.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "d"(y));
  if (!strcmp(key, "sub"))
    asm volatile("sub.rm.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "d"(y));
  if (!strcmp(key, "mul"))
    asm volatile("mul.rz.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "d"(y));
  if (!strcmp(key, "fma"))
    asm volatile("fma.rp.f64 %0,%1,%2,%3;" : "=d"(out) : "d"(x), "d"(1.0), "d"(y));
  if (!strcmp(key, "mad"))
    asm volatile("mad.rn.f64 %0,%1,%2,%3;" : "=d"(out) : "d"(1.0), "d"(y), "d"(x));
  if (!strcmp(key, "sign")) {
    bits = 0x7ff8000000000001ull;
    memcpy(&y, &bits, 8);
    asm volatile("mul.rp.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "d"(y));
  }
  if (!strcmp(key, "contract"))
    asm volatile("mul.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  if (!strcmp(key, "order"))
    asm volatile("add.rn.sat.ftz.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  if (!strcmp(key, "wide"))
    asm volatile("fma.rn.ftz.f64 %0,%1,%2,%3;" : "=d"(out) : "d"(x), "d"(y), "d"(y));
  if (!strcmp(key, "round"))
    asm volatile("div.rna.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "d"(y));
  if (!strcmp(key, "sat"))
    asm volatile("sqrt.rn.sat.f32 %0,%1;" : "=f"(r) : "f"(a));
  if (!strcmp(key, "arity"))
    asm volatile("mad.rm.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  if (!strcmp(key, "pack"))
    asm volatile("add.rp.f32x2 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  if (!strcmp(key, "type"))
    asm volatile("sub.rz.f64 %0,%1,%2;" : "=d"(out) : "d"(x), "f"(b));
  return 3;
}
