// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for packed FP16x2 (__half2) to float2 conversion
// (__half22float2, __low2float, __high2float) across asymmetric signed-zero and subnormal pairs.
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

uint32_t f32_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

struct Case {
  const char* name;
  uint16_t x;
  uint16_t y;
};

constexpr Case kCases[] = {
    {"pz_nz", 0x0000u, 0x8000u},         // (+0.0, -0.0)
    {"nz_pz", 0x8000u, 0x0000u},         // (-0.0, +0.0)
    {"pz_pz", 0x0000u, 0x0000u},         // (+0.0, +0.0)
    {"nz_nz", 0x8000u, 0x8000u},         // (-0.0, -0.0)
    {"pz_pminsub", 0x0000u, 0x0001u},    // (+0.0, +2^-24)
    {"nminsub_nz", 0x8001u, 0x8000u},    // (-2^-24, -0.0)
    {"pmaxsub_nz", 0x03FFu, 0x8000u},    // (+max_subnormal, -0.0)
    {"pz_nmaxsub", 0x0000u, 0x83FFu},    // (+0.0, -max_subnormal)
    {"sub_asym1", 0x0001u, 0x8002u},     // (+1*2^-24, -2*2^-24)
    {"sub_asym2", 0x8003u, 0x03FFu},     // (-3*2^-24, +max_subnormal)
    {"sub_asym3", 0x0200u, 0x8201u},     // (+half_maxsub, -half_maxsub-ulp)
    {"sub_asym4", 0x83FFu, 0x0001u},     // (-max_subnormal, +min_subnormal)
    {"sub_norm_p", 0x03FFu, 0x0400u},    // (+max_subnormal, +min_normal)
    {"norm_sub_n", 0x8400u, 0x83FFu},    // (-min_normal, -max_subnormal)
    {"max_nz", 0x7BFFu, 0x8000u},        // (+max_finite, -0.0)
    {"pz_ninf", 0x0000u, 0xFC00u},       // (+0.0, -Inf)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __half2 in = __halves2half2(__ushort_as_half(tc.x), __ushort_as_half(tc.y));
    const float2 f2 = __half22float2(in);
    const float lo = __low2float(in);
    const float hi = __high2float(in);
    std::printf("h2f2 %s %08x %08x %08x %08x\n",
                tc.name, f32_bits(f2.x), f32_bits(f2.y), f32_bits(lo), f32_bits(hi));
  }
  return 0;
}
