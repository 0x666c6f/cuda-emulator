// SPDX-License-Identifier: Apache-2.0
// Scalar register mov and vector pack/unpack mov.b16/b32/b64 (PTX ISA 9.5 Section 9.7.8) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_MOV_H
#define CUDA_EMULATOR_PTX_MOV_H

#include "cuda_emu.h"

namespace emu::ptx::movops {

template <class Dst, class Src>
inline Dst copy_bits(Src v) {
  static_assert(sizeof(Dst) == sizeof(Src), "mov register widths must match");
  return ::emu::bits<Dst>(v);
}

template <class Lane, auto Value>
constexpr Lane pack_immediate() {
  static_assert(std::is_integral_v<decltype(Value)> || std::is_enum_v<decltype(Value)>,
                "mov pack requires an integer immediate");
  return static_cast<Lane>(Value);
}

inline uint16_t pack16_2x8(uint8_t a, uint8_t b) {
  return uint16_t(uint16_t(a) | (uint16_t(b) << 8));
}

inline uint32_t pack32_2x16(uint16_t a, uint16_t b) {
  return uint32_t(a) | (uint32_t(b) << 16);
}

inline uint64_t pack64_2x32(uint32_t a, uint32_t b) {
  return uint64_t(a) | (uint64_t(b) << 32);
}

inline uint64_t pack64_4x16(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
  return uint64_t(a) | (uint64_t(b) << 16) | (uint64_t(c) << 32) | (uint64_t(d) << 48);
}

template <unsigned Shift, class Out, class In>
inline Out unpack_lane(In v) {
  return static_cast<Out>(v >> Shift);
}

}  // namespace emu::ptx::movops

#endif
