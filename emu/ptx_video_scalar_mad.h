// SPDX-License-Identifier: Apache-2.0
// Scalar vmad (PTX ISA 9.5 Section 9.7.17.5) for tools/inline_ptx.py (outside API 1), as a GB10 gives it
// (tests/ptx_video_scalar_mad).
#ifndef CUDA_EMULATOR_PTX_VIDEO_SCALAR_MAD_H
#define CUDA_EMULATOR_PTX_VIDEO_SCALAR_MAD_H

#include "cuda_emu.h"

namespace emu::ptx::video_scalar_mad {

// vmad d, a, b, c: a and b are read by their types and multiplied exactly; c is signed if a or b is signed and is added
// exactly; Shift (0, 7 or 15) shifts that sum right arithmetically; .sat then clamps to the destination type; otherwise
// the low 32 bits are kept.
template <bool DSigned, bool ASigned, bool BSigned, unsigned Shift, bool Sat>
inline uint32_t word(uint32_t a, uint32_t b, uint32_t c) {
  const __int128 x = ASigned ? __int128(int32_t(a)) : __int128(a), y = BSigned ? __int128(int32_t(b)) : __int128(b);
  const __int128 z = ASigned || BSigned ? __int128(int32_t(c)) : __int128(c);
  __int128 t = (x * y + z) >> Shift;
  if (Sat) {
    const __int128 lo = DSigned ? -(__int128(1) << 31) : 0, hi = DSigned ? (__int128(1) << 31) - 1 : (__int128(1) << 32) - 1;
    t = t < lo ? lo : t > hi ? hi : t;
  }
  return uint32_t(t);
}

}  // namespace emu::ptx::video_scalar_mad

#endif
