// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for packed FP16x2 (__half2) negation (__hneg2 and unary -)
// across signed-zero and asymmetric finite pairs.
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void emit(const char* tag, const char* name, __half2 v) {
  unsigned char b[4];
  std::memcpy(b, static_cast<const void*>(&v), 4);
  const uint16_t lo = __half_as_ushort(__low2half(v));
  const uint16_t hi = __half_as_ushort(__high2half(v));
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
    {"pz_one", 0x0000u, 0x3C00u},       // (+0.0, +1.0)
    {"m1p5_nz", 0xBE00u, 0x8000u},      // (-1.5, -0.0)
    {"psub_nz", 0x0001u, 0x8000u},      // (+min_subnormal, -0.0)
    {"nz_mmax", 0x8000u, 0xFBFFu},      // (-0.0, -max_finite)
    {"one_m2", 0x3C00u, 0xC000u},       // (+1.0, -2.0)
    {"m0p25_max", 0xB400u, 0x7BFFu},    // (-0.25, +max_finite)
    {"pnorm_nsub", 0x0400u, 0x8001u},   // (+min_normal, -min_subnormal)
    {"m3p5_0p5", 0xC300u, 0x3800u},     // (-3.5, +0.5)
    {"pinf_nz", 0x7C00u, 0x8000u},      // (+Inf, -0.0)
    {"pz_ninf", 0x0000u, 0xFC00u},      // (+0.0, -Inf)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __half2 in = __halves2half2(__ushort_as_half(tc.x), __ushort_as_half(tc.y));
    const __half2 n1 = __hneg2(in);
    const __half2 n2 = -in;
    const __half2 nn = __hneg2(n1);
    const __half2 uu = -n2;
    emit("hneg2", tc.name, n1);
    emit("uneg", tc.name, n2);
    emit("hneg2_2", tc.name, nn);
    emit("uneg_2", tc.name, uu);
  }
  return 0;
}
