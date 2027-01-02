// SPDX-License-Identifier: Apache-2.0
// Relocated installed consumer check for packed BF16x2 (__nv_bfloat162) NaN classification (__hisnan2)
// across mixed finite, signed-zero, infinity, and quiet/signaling NaN pairs.
#include <cuda_bf16.h>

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
    {"fin_qnan", 0x3F80u, 0x7FC0u},     // (+1.0, +qNaN)
    {"qnan_fin", 0x7FC0u, 0x3F80u},     // (+qNaN, +1.0)
    {"nz_nqnan", 0x8000u, 0xFFC1u},     // (-0.0, -qNaN)
    {"nqnan_pz", 0xFFC1u, 0x0000u},     // (-qNaN, +0.0)
    {"snan_fin", 0x7F81u, 0x3F80u},     // (+sNaN, +1.0)
    {"mfin_nsnan", 0xBF80u, 0xFF81u},   // (-1.0, -sNaN)
    {"pinf_qnan", 0x7F80u, 0x7FC0u},    // (+Inf, +qNaN)
    {"nqnan_ninf", 0xFFC1u, 0xFF80u},   // (-qNaN, -Inf)
    {"max_pinf", 0x7F7Fu, 0x7F80u},     // (+max_finite, +Inf)
    {"ninf_mmax", 0xFF80u, 0xFF7Fu},    // (-Inf, -max_finite)
    {"both_nan1", 0x7FC1u, 0xFF81u},    // (+qNaN, -sNaN)
    {"both_nan2", 0x7FFFu, 0xFFFFu},    // (+canon_NaN, -canon_NaN)
    {"pz_nz", 0x0000u, 0x8000u},        // (+0.0, -0.0)
    {"psub_mmax", 0x0001u, 0xFF7Fu},    // (+min_subnormal, -max_finite)
};

}  // namespace

int main() {
  for (const auto& tc : kCases) {
    const __nv_bfloat162 in = __halves2bfloat162(__ushort_as_bfloat16(tc.x), __ushort_as_bfloat16(tc.y));
    const __nv_bfloat162 p = __hisnan2(in);
    unsigned char b[4];
    std::memcpy(b, static_cast<const void*>(&p), 4);
    const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(p));
    const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(p));
    const int slo = __hisnan(__low2bfloat16(in)) ? 1 : 0;
    const int shi = __hisnan(__high2bfloat16(in)) ? 1 : 0;
    std::printf("hisnan2 %s %02x%02x%02x%02x %04x %04x %d %d\n",
                tc.name,
                unsigned(b[0]), unsigned(b[1]), unsigned(b[2]), unsigned(b[3]),
                unsigned(lo), unsigned(hi), slo, shi);
  }
  return 0;
}
