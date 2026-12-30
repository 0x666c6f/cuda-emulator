// SPDX-License-Identifier: Apache-2.0
// Extended-precision integer carry-chain operations (PTX ISA 9.5 Section 9.7.2) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_CARRY_H
#define CUDA_EMULATOR_PTX_CARRY_H

#include "cuda_emu.h"

namespace emu::ptx::carry {

// On GB10 sm_121a (CUDA 13.5 ptxas), madc.hi.{u16,s16} lowers through 32-bit IMAD.HI.X,
// taking bits [47:32] (>> 32) of the 32-bit widened product rather than bits [31:16].
template <bool Signed>
inline uint16_t mul_hi_carry16(uint16_t a, uint16_t b) {
  if constexpr (Signed) {
    const int32_t p = int32_t(int16_t(a)) * int32_t(int16_t(b));
    return p < 0 ? uint16_t(0xFFFFu) : uint16_t(0u);
  }
  return uint16_t(0u);
}

template <bool Signed>
inline uint32_t mul_hi(uint32_t a, uint32_t b) {
  if constexpr (Signed) {
    return uint32_t(uint64_t(int64_t(int32_t(a)) * int64_t(int32_t(b))) >> 32);
  }
  return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
}

template <bool Signed>
inline uint64_t mul_hi(uint64_t a, uint64_t b) {
  if constexpr (Signed) {
    const __int128 p = __int128(int64_t(a)) * __int128(int64_t(b));
    return uint64_t((unsigned __int128)(p) >> 64);
  }
  return uint64_t(((unsigned __int128)(a) * (unsigned __int128)(b)) >> 64);
}

inline uint32_t add_cc(uint32_t a, uint32_t b, uint32_t& cf) {
  const uint64_t s = uint64_t(a) + uint64_t(b);
  cf = uint32_t(s >> 32);
  return uint32_t(s);
}

inline uint64_t add_cc(uint64_t a, uint64_t b, uint32_t& cf) {
  const unsigned __int128 s = (unsigned __int128)(a) + (unsigned __int128)(b);
  cf = uint32_t(s >> 64);
  return uint64_t(s);
}

template <bool WriteCC>
inline uint16_t addc(uint16_t a, uint16_t b, uint32_t& cf) {
  static_assert(!WriteCC, "addc.cc.u16/s16 is rejected on sm_121a");
  return uint16_t(uint32_t(a) + uint32_t(b) + (cf & 1u));
}

template <bool WriteCC>
inline uint32_t addc(uint32_t a, uint32_t b, uint32_t& cf) {
  const uint64_t s = uint64_t(a) + uint64_t(b) + uint64_t(cf & 1u);
  if constexpr (WriteCC) cf = uint32_t(s >> 32);
  return uint32_t(s);
}

template <bool WriteCC>
inline uint64_t addc(uint64_t a, uint64_t b, uint32_t& cf) {
  const unsigned __int128 s = (unsigned __int128)(a) + (unsigned __int128)(b) + (unsigned __int128)(cf & 1u);
  if constexpr (WriteCC) cf = uint32_t(s >> 64);
  return uint64_t(s);
}

// On NVIDIA GB10 sm_121a, CC.CF uses true carry-out polarity for subtraction:
// sub.cc computes a + (~b) + 1 with CC.CF = (a >= b), and subc computes a + (~b) + CC.CF = a - b - (1 - CC.CF).
inline uint32_t sub_cc(uint32_t a, uint32_t b, uint32_t& cf) {
  cf = a >= b ? 1u : 0u;
  return uint32_t(a - b);
}

inline uint64_t sub_cc(uint64_t a, uint64_t b, uint32_t& cf) {
  cf = a >= b ? 1u : 0u;
  return uint64_t(a - b);
}

template <bool WriteCC>
inline uint16_t subc(uint16_t a, uint16_t b, uint32_t& cf) {
  static_assert(!WriteCC, "subc.cc.u16/s16 is rejected on sm_121a");
  const uint32_t borrow = 1u - (cf & 1u);
  return uint16_t(uint32_t(a) - uint32_t(b) - borrow);
}

template <bool WriteCC>
inline uint32_t subc(uint32_t a, uint32_t b, uint32_t& cf) {
  const uint64_t borrow = uint64_t(1u - (cf & 1u));
  const uint64_t subtrahend = uint64_t(b) + borrow;
  const uint32_t out = uint32_t(uint64_t(a) - subtrahend);
  if constexpr (WriteCC) cf = uint64_t(a) >= subtrahend ? 1u : 0u;
  return out;
}

template <bool WriteCC>
inline uint64_t subc(uint64_t a, uint64_t b, uint32_t& cf) {
  const unsigned __int128 borrow = (unsigned __int128)(1u - (cf & 1u));
  const unsigned __int128 subtrahend = (unsigned __int128)(b) + borrow;
  const uint64_t out = uint64_t((unsigned __int128)(a) - subtrahend);
  if constexpr (WriteCC) cf = (unsigned __int128)(a) >= subtrahend ? 1u : 0u;
  return out;
}

template <class T>
inline T mad_lo_cc(T a, T b, T c, uint32_t& cf) {
  return add_cc(T(a * b), c, cf);
}

template <bool Signed, class T>
inline T mad_hi_cc(T a, T b, T c, uint32_t& cf) {
  return add_cc(mul_hi<Signed>(a, b), c, cf);
}

template <bool WriteCC, class T>
inline T madc_lo(T a, T b, T c, uint32_t& cf) {
  return addc<WriteCC>(T(a * b), c, cf);
}

template <bool Signed, bool WriteCC, class T>
inline T madc_hi(T a, T b, T c, uint32_t& cf) {
  if constexpr (std::is_same_v<T, uint16_t>) {
    return addc<WriteCC>(mul_hi_carry16<Signed>(a, b), c, cf);
  } else {
    return addc<WriteCC>(mul_hi<Signed>(a, b), c, cf);
  }
}

}  // namespace emu::ptx::carry

#endif
