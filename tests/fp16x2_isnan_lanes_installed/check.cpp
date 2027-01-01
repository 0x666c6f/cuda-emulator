// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for packed FP16x2 (__half2) NaN classification (__hisnan2)
// across mixed finite, signed-zero, infinity, and quiet/signaling NaN pairs.
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

struct Case {
  const char* name;
  uint16_t x;
  uint16_t y;
};

constexpr Case kCases[] = {
    {"fin_qnan", 0x3C00u, 0x7E00u},     // (+1.0, +qNaN)
    {"qnan_fin", 0x7E00u, 0x3C00u},     // (+qNaN, +1.0)
    {"nz_nqnan", 0x8000u, 0xFE01u},     // (-0.0, -qNaN)
    {"nqnan_pz", 0xFE01u, 0x0000u},     // (-qNaN, +0.0)
    {"snan_fin", 0x7C01u, 0x3C00u},     // (+sNaN, +1.0)
    {"mfin_nsnan", 0xBC00u, 0xFC01u},   // (-1.0, -sNaN)
    {"pinf_qnan", 0x7C00u, 0x7E00u},    // (+Inf, +qNaN)
    {"nqnan_ninf", 0xFE01u, 0xFC00u},   // (-qNaN, -Inf)
    {"max_pinf", 0x7BFFu, 0x7C00u},     // (+max_finite, +Inf)
    {"ninf_mmax", 0xFC00u, 0xFBFFu},    // (-Inf, -max_finite)
    {"both_nan1", 0x7E01u, 0xFC01u},    // (+qNaN, -sNaN)
    {"both_nan2", 0x7FFFu, 0xFFFFu},    // (+canon_NaN, -canon_NaN)
    {"pz_nz", 0x0000u, 0x8000u},        // (+0.0, -0.0)
    {"psub_mmax", 0x0001u, 0xFBFFu},    // (+min_subnormal, -max_finite)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __half2 in = __halves2half2(__ushort_as_half(tc.x), __ushort_as_half(tc.y));
    const __half2 p = __hisnan2(in);
    unsigned char b[4];
    std::memcpy(b, static_cast<const void*>(&p), 4);
    const uint16_t lo = __half_as_ushort(__low2half(p));
    const uint16_t hi = __half_as_ushort(__high2half(p));
    const int slo = __hisnan(__low2half(in)) ? 1 : 0;
    const int shi = __hisnan(__high2half(in)) ? 1 : 0;
    std::printf("hisnan2 %s %02x%02x%02x%02x %04x %04x %d %d\n",
                tc.name,
                unsigned(b[0]), unsigned(b[1]), unsigned(b[2]), unsigned(b[3]),
                unsigned(lo), unsigned(hi), slo, shi);
  }
  return 0;
}
