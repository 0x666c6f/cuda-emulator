// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
#include "cuda_builtins.h"
#include "ptx_traps.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  alignas(128) static thread_local uint32_t storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(1, 32, 0, [&] {
    const auto a = emu::bits<double>(uint64_t(0x7ff0000000000001ull));
    const auto b = emu::bits<double>(uint64_t(0x7ff8000000000002ull));
    const auto c = emu::bits<double>(uint64_t(0xfff8000000000001ull));
    double x;
    float f = 1;
    uint16_t h = 2;
    if (!strcmp(mode, "payload")) asm volatile("max.f64 %0,%1,%2;" : "=d"(x) : "d"(a), "d"(b));
    if (!strcmp(mode, "sign")) asm volatile("min.f64 %0,%1,%2;" : "=d"(x) : "d"(a), "d"(c));
    if (!strcmp(mode, "double")) asm volatile("min.NaN.f64 %0,%1,%2;" : "=d"(x) : "d"(a), "d"(b));
    if (!strcmp(mode, "xor")) asm volatile("max.xorsign.f32 %0,%1,%1;" : "=f"(f) : "f"(f));
    if (!strcmp(mode, "abs")) asm volatile("min.abs.f32 %0,%1,%1;" : "=f"(f) : "f"(f));
    if (!strcmp(mode, "arity")) asm volatile("max.xorsign.abs.f32 %0,%1,%1,%1;" : "=f"(f) : "f"(f));
    if (!strcmp(mode, "flush")) asm volatile("max.ftz.bf16 %0,%1,%1;" : "=h"(h) : "h"(h));
    if (!strcmp(mode, "kind")) asm volatile("min.f16 %0,%1,%1;" : "=h"(h) : "f"(f));
    if (!strcmp(mode, "register")) asm volatile("min.f64 %0,%1,%1;" : "=f"(f) : "d"(b));
    if (!strcmp(mode, "vector")) asm volatile("max.f32x2 %0,%1,%1;" : "=d"(x) : "d"(a));
  });
}
