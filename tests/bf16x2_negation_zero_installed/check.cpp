// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for packed BF16x2 (__nv_bfloat162) negation (__hneg2 and unary -)
// across signed-zero and asymmetric finite pairs.
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void emit(const char* tag, const char* name, __nv_bfloat162 v) {
  unsigned char b[4];
  std::memcpy(b, static_cast<const void*>(&v), 4);
  const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(v));
  const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(v));
  std::printf("%s %s %02x%02x%02x%02x %04x %04x\n",
              tag, name,
              unsigned(b[0]), unsigned(b[1]), unsigned(b[2]), unsigned(b[3]),
              unsigned(lo), unsigned(hi));
}

struct Case {
  const char* name;
  uint16_t x;
  uint16_t y;
};

constexpr Case kCases[] = {
    {"pz_nz", 0x0000u, 0x8000u},        // (+0.0, -0.0)
    {"nz_pz", 0x8000u, 0x0000u},        // (-0.0, +0.0)
    {"pz_pz", 0x0000u, 0x0000u},        // (+0.0, +0.0)
    {"nz_nz", 0x8000u, 0x8000u},        // (-0.0, -0.0)
    {"pz_one", 0x0000u, 0x3F80u},       // (+0.0, +1.0)
    {"m1p5_nz", 0xBFC0u, 0x8000u},      // (-1.5, -0.0)
    {"psub_nz", 0x0001u, 0x8000u},      // (+min_subnormal, -0.0)
    {"nz_mmax", 0x8000u, 0xFF7Fu},      // (-0.0, -max_finite)
    {"one_m2", 0x3F80u, 0xC000u},       // (+1.0, -2.0)
    {"m0p25_max", 0xBE80u, 0x7F7Fu},    // (-0.25, +max_finite)
    {"pnorm_nsub", 0x0080u, 0x8001u},   // (+min_normal, -min_subnormal)
    {"m3p5_0p5", 0xC060u, 0x3F00u},     // (-3.5, +0.5)
    {"pinf_nz", 0x7F80u, 0x8000u},      // (+Inf, -0.0)
    {"pz_ninf", 0x0000u, 0xFF80u},      // (+0.0, -Inf)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __nv_bfloat162 in = __halves2bfloat162(__ushort_as_bfloat16(tc.x), __ushort_as_bfloat16(tc.y));
    const __nv_bfloat162 n1 = __hneg2(in);
    const __nv_bfloat162 n2 = -in;
    const __nv_bfloat162 nn = __hneg2(n1);
    const __nv_bfloat162 uu = -n2;
    emit("hneg2", tc.name, n1);
    emit("uneg", tc.name, n2);
    emit("hneg2_2", tc.name, nn);
    emit("uneg_2", tc.name, uu);
  }
  return 0;
}
