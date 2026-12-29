// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
#include "cuda_builtins.h"
#include "ptx_traps.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  double d = 0.25;
  float f = 0.5f;
  uint32_t u = 0;
  if (!strcmp(mode, "mode")) asm volatile("cvt.rna.f32.f64 %0,%1;" : "=f"(f) : "d"(d));
  if (!strcmp(mode, "int")) asm volatile("cvt.rn.s32.f64 %0,%1;" : "=r"(u) : "d"(d));
  if (!strcmp(mode, "tofp")) asm volatile("cvt.rpi.f32.s32 %0,%1;" : "=f"(f) : "r"(u));
  if (!strcmp(mode, "wide")) asm volatile("cvt.rp.f64.f32 %0,%1;" : "=d"(d) : "f"(f));
  if (!strcmp(mode, "ftz")) asm volatile("cvt.rmi.ftz.u32.f64 %0,%1;" : "=r"(u) : "d"(d));
  if (!strcmp(mode, "order")) asm volatile("cvt.rz.sat.ftz.f32.f64 %0,%1;" : "=f"(f) : "d"(d));
  if (!strcmp(mode, "type")) asm volatile("cvt.rn.f32.f64 %0,%1;" : "=f"(f) : "f"(f));
  if (!strcmp(mode, "out")) asm volatile("cvt.rzi.u32.f32 %0,%1;" : "=f"(f) : "f"(f));
  if (!strcmp(mode, "arity")) asm volatile("cvt.rni.s32.f32 %0,%1,%1;" : "=r"(u) : "f"(f));
  if (!strcmp(mode, "local")) {
    asm volatile("{ .reg .f64 t; cvt.f64.f32 t,%1; cvt.rpi.s32.f64 %0,t; }" : "=r"(u) : "f"(f));
    return u == 1 ? 0 : 3;
  }
  return 4;
}
