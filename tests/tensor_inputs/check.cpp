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
    if (!finite) continue;
    const uint32_t half = emu::half_rn(lo) | (uint32_t(emu::half_rn(hi)) << 16);
    const uint32_t bf = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    for (uint32_t codes : {pair, pair | 0xff7f0000u}) {
      if (e4m3x2_to_f16x2(codes) != half || e4m3x2_to_bf16x2(codes) != bf) {
        fprintf(stderr, "wrong conversion at %08x\n", codes);
        return false;
      }
    }
    ++checked;
  }
  printf("%u finite pairs, both widths, clean and poisoned upper bits\n", checked);
  return checked == 254 * 254;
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
  if (!strcmp(mode, "fp16_nan_lo")) e4m3x2_to_f16x2(0x387f);
  if (!strcmp(mode, "fp16_nan_hi")) e4m3x2_to_f16x2(0xff38);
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
