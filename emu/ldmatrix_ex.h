// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Additional ldmatrix.sync.aligned.m8n8 variants
// (x1, x2, and transposed x1/x2/x4) outside API 1 without altering ABI 2.
#ifndef CUDA_EMU_LDMATRIX_EX_H
#define CUDA_EMU_LDMATRIX_EX_H

#include "cuda_emu.h"

namespace emu::ldmatrix_ex {
namespace detail {

template <int N, bool Trans>
inline void ldmatrix_warp_ex(Lane* const l[32]) {
  const uint8_t* row[32];
  for (uint32_t i = 0; i < 32; ++i) {
    uint64_t p = 0;
    memcpy(&p, l[i]->in, 8);
    row[i] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
  }
  for (uint32_t i = 0; i < 32; ++i) {
    const uint32_t g = i / 4, t = i % 4;
    for (int r = 0; r < N; ++r) {
      if constexpr (!Trans) {
        memcpy(&l[i]->out[r], row[8 * r + g] + 4 * t, 4);
      } else {
        uint16_t lo = 0, hi = 0;
        memcpy(&lo, row[8 * r + 2 * t] + 2 * g, 2);
        memcpy(&hi, row[8 * r + 2 * t + 1] + 2 * g, 2);
        l[i]->out[r] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
      }
    }
  }
}

template <int N, bool Trans>
inline void dispatch(uint32_t r[N], const void* p) {
  if (!B.cur) stop("ldmatrix_ex outside a running fiber");
  if (!r) stop("ldmatrix_ex needs nonnull output registers");
  check_shared(p, 16, 16, "ldmatrix: a row is outside shared memory or not aligned");
  const uint64_t a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
  uint32_t in[2];
  memcpy(in, &a, 8);
  memcpy(r, warp_op(ldmatrix_warp_ex<N, Trans>, in, 2).out, static_cast<size_t>(N) * 4u);
}

}  // namespace detail

inline void x1(uint32_t r[1], const void* p) { detail::dispatch<1, false>(r, p); }
inline void x2(uint32_t r[2], const void* p) { detail::dispatch<2, false>(r, p); }
inline void x1_trans(uint32_t r[1], const void* p) { detail::dispatch<1, true>(r, p); }
inline void x2_trans(uint32_t r[2], const void* p) { detail::dispatch<2, true>(r, p); }
inline void x4_trans(uint32_t r[4], const void* p) { detail::dispatch<4, true>(r, p); }

}  // namespace emu::ldmatrix_ex

#endif
