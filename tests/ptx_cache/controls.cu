// SPDX-License-Identifier: Apache-2.0
// Emulator only. No invalid address is sent to the device.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cuda_builtins.h"
#include "device_math.h"
#include "ptx_traps.h"
#ifndef rsqrt
#error "ptx_traps.h lost the public rsqrt macro"
#endif

using U = uint32_t;
using H = uint16_t;
using L = uint64_t;
alignas(128) static thread_local U storage[4096];
alignas(16) static U data[32] = {0, 0x7f812345, 0x7ff00000, 0xff800000};

static U* forbidden() {
  // A later refusal in one template must precede even operand evaluation.
  std::_Exit(71);
}

#define MODE(x) (strcmp(mode, x) == 0)
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  emu::shared_region(storage, sizeof(storage));
  emu::weights(data + 2, 8);
  emu::run_grid(1, 32, 128, [&] {
    if (threadIdx.x != 0) return;
    U a = 1, b = 2;
    H h = 3;
    L l = 4;
    float f = 5;
    if (MODE("order")) {
      float root;
      const float x = 4.0f;
      asm volatile("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(root) : "f"(x));
      if (__float_as_uint(root) != 0x3f000000u || rsqrt(4.0f) != 0.5f) std::_Exit(55);
    }
    if (MODE("edges")) {
      // The weight table occupies bytes 8..15. Even when the value has a
      // wider register, the *memory* width decides access and protection.
      auto* bytes = reinterpret_cast<unsigned char*>(data);
      a = 0x98765481u;
      asm volatile("st.global.wt.u8 [%0],%1;" :: "l"(bytes + 7), "r"(a) : "memory");
      asm volatile("st.global.wt.u8 [%0],%1;" :: "l"(bytes + 16), "r"(a) : "memory");
      asm volatile("ld.global.cs.s8 %0,[%1];" : "=l"(l) : "l"(bytes + 7));
      asm volatile("ld.global.nc.v2.b32 {%0,%1},[%2];" : "=r"(a), "=r"(b) : "l"(bytes + 8));
      if (l != 0xffffffffffffff81ull || a != 0x7ff00000u || b != 0xff800000u ||
          data[1] != 0x81812345u || data[4] != 0x81u) std::_Exit(56);
    }
    if (MODE("first")) asm volatile("st.global.wt.u8 [%0],%1;" :: "l"(data + 2), "r"(a));
    if (MODE("last")) asm volatile("st.global.wt.u8 [%0],%1;" :: "l"(reinterpret_cast<char*>(data) + 15), "r"(a));
    if (MODE("empty")) asm volatile("st.global.wt.u32 [%1],%0;" :: "r"(a), "l"(L(0)));
    if (MODE("misaligned")) asm volatile("st.global.cs.v2.u32 [%2],{%0,%1};" :: "r"(a), "r"(b), "l"(data + 1));
    if (MODE("weights")) asm volatile("st.global.wb.u32 [%1],%0;" :: "r"(a), "l"(data + 3));
    if (MODE("overlap")) asm volatile("st.global.cg.v2.u64 [%2],{%0,%1};" :: "l"(l), "l"(l), "l"(data));
    if (MODE("nc")) asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(l), "=l"(l) : "l"(data));
    if (MODE("shared")) asm volatile("st.global.cg.u16 [%1],%0;" :: "h"(h), "l"(storage));
    if (MODE("wrong-space")) asm volatile("ld.global.cv.f32 %0,[%1];" : "=f"(f) : "l"(storage));
    if (MODE("wide")) asm volatile("ld.global.ca.v4.u64 {%0,%1,%2,%3},[%4];" : "=l"(l) : "l"(data));
    if (MODE("bad-load")) asm volatile("ld.global.wt.s32 %0,[%1];" : "=r"(a) : "l"(data));
    if (MODE("bad-store")) asm volatile("st.global.ca.b32 [%0],%1;" :: "l"(data), "r"(a));
    if (MODE("tail")) asm volatile("st.global.wt.s8 [%0],%1; st.global.cg.b128 [%0],%1;" :: "l"(forbidden()), "r"(a));
    if (MODE("float")) asm volatile("st.global.cs.f32 [%1],%0;" :: "l"(l), "l"(data));
    if (MODE("size")) asm volatile("ld.global.cg.f64 %0,[%1];" : "=f"(f) : "l"(data));
    if (MODE("narrow")) asm volatile("ld.global.cs.u32 %0,[%1];" : "=h"(h) : "l"(data));
    if (MODE("mixed")) asm volatile("st.global.cs.v2.s16 [%2],{%0,%1};" :: "r"(a), "h"(h), "l"(data));
    if (MODE("duplicate")) asm volatile("ld.global.lu.v2.u32 {%0,%0},[%1];" : "=r"(a) : "l"(data));
    if (MODE("shape")) asm volatile("st.global.wt.v4.u32 [%2],{%0,%1};" :: "r"(a), "r"(b), "l"(data));
    if (MODE("address")) asm volatile("ld.global.ca.s8 %0,[%1];" : "=r"(a) : "r"(b));
    if (MODE("suffix")) asm volatile("ld.global.ca.s8.extra %0,[%1];" : "=r"(a) : "l"(data));
  });
}
