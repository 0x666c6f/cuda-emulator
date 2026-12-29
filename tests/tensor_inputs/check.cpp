#include "tensor_inputs.h"

namespace {
using namespace emu::tensor_inputs;

// Independent scalar reference, using arithmetic rather than exponent rebiasing.
float scalar(uint32_t code) {
  const int e = (code >> 3) & 15;
  if (e == 15 && (code & 7) == 7) return NAN;
  const int significand = (code & 7) + (e ? 8 : 0);
  const float value = ldexpf(float(significand), e ? e - 10 : -9);
  return code & 128 ? -value : value;
}

bool pairs() {
  unsigned checked = 0;
  for (uint32_t pair = 0; pair <= 0xffff; ++pair) {
    const float lo = scalar(pair & 255), hi = scalar(pair >> 8);
    const bool finite = isfinite(lo) && isfinite(hi);
    if (detail::finite_pair(pair) != finite || detail::finite_pair(pair | 0xff7f0000u) != finite) return false;
    const auto fp16 = [](float x) -> uint32_t { return isnan(x) ? 0x7fffu : emu::half_rn(x); };
    const uint32_t half = fp16(lo) | (fp16(hi) << 16);
    const uint32_t bf = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    for (uint32_t codes : {pair, pair | 0xff7f0000u}) {
      if (e4m3x2_to_f16x2(codes) != half || (finite && e4m3x2_to_bf16x2(codes) != bf)) {
        fprintf(stderr, "wrong conversion at %08x\n", codes);
        return false;
      }
    }
    checked += finite;
  }
  printf("65536 FP16 pairs, %u finite BF16 pairs, clean and poisoned upper bits\n", checked);
  return checked == 254 * 254;
}

// One head of a four-code key, in scan order. All finite products and
// partial sums in these cases are exact. A NaN must reach the clamp even
// when the corresponding query component is zero.
bool nan_keys() {
  constexpr float query[] = {1, 2, 0, 4};
  for (unsigned pos = 0; pos < 4; ++pos) {
    for (uint32_t code : {0x38u, 0x40u, 0x7fu, 0xffu}) {
      const uint32_t word = 0x38383838u ^ ((code ^ 0x38u) << (8 * pos));
      float dot = 0;
      for (unsigned i = 0; i < 4; i += 2) {
        const uint32_t pair = e4m3x2_to_f16x2(word >> (8 * i));
        dot = __fmaf_rn(query[i], emu::float_of_half(uint16_t(pair)), dot);
        dot = __fmaf_rn(query[i + 1], emu::float_of_half(uint16_t(pair >> 16)), dot);
      }
      const bool nan = (code & 127) == 127;
      const float score = fmaxf(__fmul_rn(dot, 0.5f), 0.0f);
      const float expected = nan ? 0.0f : (7.0f + (code == 0x40 ? query[pos] : 0.0f)) / 2;
      if (bool(isnan(dot)) != nan || __float_as_uint(score) != __float_as_uint(expected)) {
        fprintf(stderr, "wrong head contribution for key %08x\n", word);
        return false;
      }
    }
  }
  return true;
}

bool loads() {
  alignas(128) uint32_t words[48];
  for (unsigned i = 0; i < 48; ++i) words[i] = 0x80000000u ^ (i * 0x01030507u);
  for (unsigned i = 4; i < 44; i += 4) {
    const uint4 v = gather16(words + 4, 160, words + i);
    if (v.x != words[i] || v.y != words[i + 1] || v.z != words[i + 2] || v.w != words[i + 3]) return false;
    words[i + 2] ^= 0xffffffffu;
    if (gather16(words + 4, 160, words + i).z != words[i + 2]) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* mode = argv[1];
  if (!strcmp(mode, "values")) return pairs() && loads() ? 0 : 1;
  if (!strcmp(mode, "nan_keys")) return nan_keys() ? 0 : 1;
  if (!strcmp(mode, "bf16_nan_lo")) e4m3x2_to_bf16x2(0x38ff);
  if (!strcmp(mode, "bf16_nan_hi")) e4m3x2_to_bf16x2(0x7f38);
  alignas(16) uint8_t mem[64] = {};
  if (!strcmp(mode, "gather_null")) gather16(mem, 64, nullptr);
  if (!strcmp(mode, "gather_unaligned")) gather16(mem, 64, mem + 4);
  if (!strcmp(mode, "gather_no_base")) gather16(nullptr, 64, mem);
  if (!strcmp(mode, "gather_before")) gather16(mem + 16, 32, mem);
  if (!strcmp(mode, "gather_short")) gather16(mem, 15, mem);
  if (!strcmp(mode, "gather_tail")) gather16(mem, 31, mem + 16);
  if (!strcmp(mode, "gather_wrap")) gather16(mem, SIZE_MAX, mem);
  return 2;
}
