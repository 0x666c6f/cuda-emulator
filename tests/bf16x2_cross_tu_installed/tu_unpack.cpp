// SPDX-License-Identifier: Apache-2.0
// Consumer TU: includes cuda_fp16.h before cuda_bf16.h and unpacks BF16x2 values from tu_pack.cpp.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

static_assert(sizeof(__nv_bfloat162) == 4, "__nv_bfloat162 must be 4 bytes");
static_assert(alignof(__nv_bfloat162) == 4, "__nv_bfloat162 must be 4-byte aligned");

__nv_bfloat162 pack_halves_bf16x2(uint16_t lo_bits, uint16_t hi_bits);
__nv_bfloat162 pack_floats_bf16x2(uint32_t lo_f32, uint32_t hi_f32);
__nv_bfloat162 pack_float2_bf16x2(uint32_t lo_f32, uint32_t hi_f32);
void combine_lanes_bf16x2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162* out_lows, __nv_bfloat162* out_highs);
void fill_pairs_bf16x2(__nv_bfloat162* out_pair, int count);

namespace {

uint32_t f32_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

uint32_t pair_word(__nv_bfloat162 v) {
  uint32_t w;
  std::memcpy(&w, static_cast<const void*>(&v), sizeof(w));
  return w;
}

void emit_pair(const char* tag, __nv_bfloat162 v) {
  unsigned char bytes[4];
  std::memcpy(bytes, static_cast<const void*>(&v), 4);
  const uint16_t lo = __bfloat16_as_ushort(__low2bfloat16(v));
  const uint16_t hi = __bfloat16_as_ushort(__high2bfloat16(v));
  const float2 f = __bfloat1622float2(v);
  std::printf("%s %02x%02x%02x%02x %08x %04x %04x %08x %08x\n",
              tag,
              unsigned(bytes[0]), unsigned(bytes[1]), unsigned(bytes[2]), unsigned(bytes[3]),
              pair_word(v), unsigned(lo), unsigned(hi), f32_bits(f.x), f32_bits(f.y));
}

struct Pair16 { uint16_t x, y; };
struct Pair32 { uint32_t x, y; };

constexpr Pair16 kHalfPairs[] = {
    {0x3F80u, 0xBF80u},  // (+1.0, -1.0)
    {0x0001u, 0x0080u},  // (+min_subnormal, +min_normal)
    {0x7F7Fu, 0x7F80u},  // (+max_finite, +Inf)
    {0x7FC1u, 0xFF81u},  // (+qNaN, -sNaN)
};

constexpr Pair32 kF32Pairs[] = {
    {0x3F808000u, 0x3F818000u},  // halfway tie to even vs odd
    {0xBF808001u, 0x3F807FFFu},  // above/below halfway with opposite signs
    {0x00008000u, 0x80008000u},  // subnormal boundary (+/-)
    {0x7F7F8000u, 0xFF7F7FFFu},  // overflow to +Inf vs max finite (-max)
    {0x7F800000u, 0xFFC00001u},  // (+Inf, -qNaN)
};

}  // namespace

int main() {
  for (const auto p : kHalfPairs) {
    emit_pair("halves", pack_halves_bf16x2(p.x, p.y));
  }
  for (const auto p : kF32Pairs) {
    emit_pair("floats_rn", pack_floats_bf16x2(p.x, p.y));
    emit_pair("float2_rn", pack_float2_bf16x2(p.x, p.y));
  }

  const __nv_bfloat162 a = pack_halves_bf16x2(0x3F80u, 0x4000u);  // (+1.0, +2.0)
  const __nv_bfloat162 b = pack_halves_bf16x2(0xC040u, 0xC080u);  // (-3.0, -4.0)
  __nv_bfloat162 lows{}, highs{};
  combine_lanes_bf16x2(a, b, &lows, &highs);
  emit_pair("lows", lows);
  emit_pair("highs", highs);
  emit_pair("low2", __low2bfloat162(a));
  emit_pair("high2", __high2bfloat162(b));

  __nv_bfloat162 pairs[8];
  fill_pairs_bf16x2(pairs, 8);
  for (int i = 0; i < 8; ++i) {
    emit_pair("arr", pairs[i]);
  }
  return 0;
}
