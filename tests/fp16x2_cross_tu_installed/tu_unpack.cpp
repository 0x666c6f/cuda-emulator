// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_runtime.h before cuda_fp16.h and unpacks FP16x2 (__half2) values from tu_pack.cpp.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if __has_include(<half.h>)
#include <half.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>

static_assert(sizeof(__half2) == 4, "__half2 must be 4 bytes");
static_assert(alignof(__half2) == 4, "__half2 must be 4-byte aligned");

__half2 pack_halves_fp16x2(uint16_t lo_bits, uint16_t hi_bits);
__half2 pack_floats_fp16x2(uint32_t lo_f32, uint32_t hi_f32);
__half2 pack_float2_fp16x2(uint32_t lo_f32, uint32_t hi_f32);
void combine_lanes_fp16x2(__half2 a, __half2 b, __half2* out_lows, __half2* out_highs);
void fill_pairs_fp16x2(__half2* out_pair, int count);

namespace {

uint32_t f32_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

uint32_t pair_word(__half2 v) {
  uint32_t w;
  std::memcpy(&w, static_cast<const void*>(&v), sizeof(w));
  return w;
}

void emit_pair(const char* tag, __half2 v) {
  unsigned char bytes[4];
  std::memcpy(bytes, static_cast<const void*>(&v), 4);
  const uint16_t lo = __half_as_ushort(__low2half(v));
  const uint16_t hi = __half_as_ushort(__high2half(v));
  const float2 f = __half22float2(v);
  std::printf("%s %02x%02x%02x%02x %08x %04x %04x %08x %08x\n",
              tag,
              unsigned(bytes[0]), unsigned(bytes[1]), unsigned(bytes[2]), unsigned(bytes[3]),
              pair_word(v), unsigned(lo), unsigned(hi), f32_bits(f.x), f32_bits(f.y));
}

struct Pair16 { uint16_t x, y; };
struct Pair32 { uint32_t x, y; };

constexpr Pair16 kHalfPairs[] = {
    {0x3C00u, 0xBC00u},  // (+1.0, -1.0)
    {0x0001u, 0x0400u},  // (+min_subnormal, +min_normal)
    {0x7BFFu, 0x7C00u},  // (+max_finite, +Inf)
    {0x7E01u, 0xFE05u},  // (+qNaN, -qNaN)
};

constexpr Pair32 kF32Pairs[] = {
    {0x3F801000u, 0x3F803000u},  // halfway tie to even vs odd in FP16
    {0xBF801001u, 0x3F800FFFu},  // above/below halfway with opposite signs
    {0x33800000u, 0xB3800000u},  // min subnormal 2^-24 (+/-)
    {0x477FF000u, 0xC77FEFFFu},  // overflow to +Inf vs max finite (-65504)
    {0x7F800000u, 0xC0000000u},  // (+Inf, -2.0)
};

}  // namespace

int main() {
  for (const auto p : kHalfPairs) {
    emit_pair("halves", pack_halves_fp16x2(p.x, p.y));
  }
  for (const auto p : kF32Pairs) {
    emit_pair("floats_rn", pack_floats_fp16x2(p.x, p.y));
    emit_pair("float2_rn", pack_float2_fp16x2(p.x, p.y));
  }

  const __half2 a = pack_halves_fp16x2(0x3C00u, 0x4000u);  // (+1.0, +2.0)
  const __half2 b = pack_halves_fp16x2(0xC200u, 0xC400u);  // (-3.0, -4.0)
  __half2 lows{}, highs{};
  combine_lanes_fp16x2(a, b, &lows, &highs);
  emit_pair("lows", lows);
  emit_pair("highs", highs);
  emit_pair("low2", __low2half2(a));
  emit_pair("high2", __high2half2(b));

  __half2 pairs[8];
  fill_pairs_fp16x2(pairs, 8);
  for (int i = 0; i < 8; ++i) {
    emit_pair("arr", pairs[i]);
  }
  return 0;
}
