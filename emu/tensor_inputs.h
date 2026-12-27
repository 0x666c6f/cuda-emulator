#ifndef SPARKPLUG_EMU_TENSOR_INPUTS_H
#define SPARKPLUG_EMU_TENSOR_INPUTS_H

#include "cuda_emu.h"

namespace emu::tensor_inputs {
namespace detail {

// E4M3FN has bias 7. Every finite nonzero value, including its smallest
// subnormal 2^-9, is normal and exactly representable in FP16 and BF16.
template <int bias, int fraction>
inline uint32_t widen(uint8_t code) {
  const uint32_t sign = uint32_t(code & 0x80) << 8;
  if (!(code & 0x7f)) return sign;
  int exponent = ((code >> 3) & 15) - 7;
  uint32_t mantissa = code & 7;
  if (exponent == -7) {
    exponent = -6;
    while (mantissa < 8) {
      mantissa <<= 1;
      --exponent;
    }
    mantissa -= 8;
  }
  return sign | (uint32_t(exponent + bias) << fraction) | (mantissa << (fraction - 3));
}

inline bool finite_pair(uint32_t codes) {
  return (codes & 0x7f) != 0x7f && (codes & 0x7f00) != 0x7f00;
}

template <int bias, int fraction>
inline uint32_t pair(uint32_t codes) {
  if (!finite_pair(codes)) stop("NaN in finite E4M3 pair");
  return widen<bias, fraction>(uint8_t(codes)) | (widen<bias, fraction>(uint8_t(codes >> 8)) << 16);
}
}  // namespace detail

// Only the low 16 input bits reach the PTX source register. Byte 0 goes
// to the low half. The BF16 path skips the exact FP16 and FP32 intermediates.
inline uint32_t e4m3x2_to_f16x2(uint32_t codes) {
  return detail::pair<15, 10>(codes);
}

inline uint32_t e4m3x2_to_bf16x2(uint32_t codes) {
  return detail::pair<127, 7>(codes);
}

// Functional data load only. Bound the complete aligned piece by the
// caller's live allocation, including any readable padding around KV rows.
// KV state can change between calls. It is not registered read-only weight.
inline uint4 gather16(const void* allocation, size_t bytes, const void* ptr) {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "four aligned words");
  const auto base = reinterpret_cast<uintptr_t>(allocation);
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  if (!ptr || address % 16) stop("gather16 needs a nonnull aligned address");
  if (!allocation || bytes > UINTPTR_MAX - base || bytes < 16 || address < base || address - base > bytes - 16)
    stop("gather16 outside allocation");
  uint4 value;
  memcpy(&value, static_cast<const uint8_t*>(allocation) + (address - base), sizeof value);
  return value;
}

}  // namespace emu::tensor_inputs
#endif
