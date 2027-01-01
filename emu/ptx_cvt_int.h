// SPDX-License-Identifier: Apache-2.0
// Integer-to-integer conversions (PTX ISA 9.5 Section 9.7.9) for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_CVT_INT_H
#define CUDA_EMULATOR_PTX_CVT_INT_H

#include "cuda_emu.h"

namespace emu::ptx::cvtint {

template <class DstU, bool DstSigned, class SrcU, bool SrcSigned, bool Sat>
inline DstU convert(SrcU raw) {
  const __int128 val = SrcSigned
      ? __int128(static_cast<std::make_signed_t<SrcU>>(raw))
      : __int128(raw);
  if constexpr (!Sat) {
    return static_cast<DstU>(val);
  }
  constexpr unsigned W = 8u * sizeof(DstU);
  const __int128 lo = DstSigned ? -(__int128(1) << (W - 1u)) : __int128(0);
  const __int128 hi = DstSigned ? ((__int128(1) << (W - 1u)) - 1) : ((__int128(1) << W) - 1);
  const __int128 clamped = val < lo ? lo : (val > hi ? hi : val);
  return static_cast<DstU>(clamped);
}

// Extension is governed by the PTX instruction type and the destination
// register width, independently of the signedness of the C++ operand.
template <class Reg, bool Signed, class Narrow>
inline Reg extend(Narrow value) {
  if constexpr (Signed)
    return static_cast<Reg>(static_cast<std::make_signed_t<Narrow>>(value));
  return static_cast<Reg>(value);
}

}  // namespace emu::ptx::cvtint

#endif
