// SPDX-License-Identifier: Apache-2.0
// Deliberately malformed PTX is compiled only with the emulator. Include
// the device-math aliases before the translator as a header-order check.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cuda_builtins.h"
#include "device_math.h"
#include "ptx_traps.h"
#if !defined(fma) || !defined(tanh) || !defined(rsqrt) || !defined(sqrt)
#error "PTX translation lost device-math aliases"
#endif

static float forbidden() { std::_Exit(71); }
#define MODE(name) (!strcmp(argv[1], name))
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  alignas(128) static thread_local uint32_t scratch[2048];
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x) return;
    float x = 1.0f;
    double y = 1.0;
    uint16_t h = 0;
    uint32_t w = 0;
    if (MODE("mix")) {
      asm volatile("cos.approx.2pi.ftz.f32 %0,%1;" : "=f"(x) : "f"(0.5f));
      asm volatile("rsqrt.approx.f64 %0,%1;" : "=d"(y) : "d"(4.0));
      if (x != -1.0f || y != 0.5 || rsqrt(4.0f) != 0.5f || tanhf(0.0f) != 0.0f) std::_Exit(3);
    }
    if (MODE("unit")) asm("sin.approx.2pi.f32 %0,%1;" : "=f"(x) : "f"(x));
    if (MODE("order")) asm("cos.approx.ftz.2pi.f32 %0,%1;" : "=f"(x) : "f"(x));
    if (MODE("wide")) asm("rcp.approx.f64 %0,%1;" : "=d"(y) : "d"(y));
    if (MODE("full")) asm("div.full.f64 %0,%1,%1;" : "=d"(y) : "d"(y));
    if (MODE("round")) asm("div.approx.rn.f32 %0,%1,%1;" : "=f"(x) : "f"(x));
    if (MODE("ftz")) asm("tanh.approx.ftz.f32 %0,%1;" : "=f"(x) : "f"(x));
    if (MODE("small")) asm("ex2.approx.ftz.f16 %0,%1;" : "=h"(h) : "h"(h));
    if (MODE("bfloat")) asm("ex2.approx.bf16x2 %0,%1;" : "=r"(w) : "r"(w));
    if (MODE("shape")) asm("tanh.approx.f16x2 %0,%1;" : "=h"(h) : "h"(h));
    if (MODE("argc")) asm("div.approx.ftz.f32 %0,%1;" : "=f"(x) : "f"(x));
    if (MODE("source")) asm("rsqrt.approx.f64 %0,%1;" : "=d"(y) : "f"(x));
    if (MODE("late")) asm("sin.approx.f32 %0,%1; sqrt.approx.f64 %0,%1;" : "=f"(x) : "f"(forbidden()));
  });
}
