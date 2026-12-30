#ifndef CUDA_EMU_PTX_CONST_LD_H
#define CUDA_EMU_PTX_CONST_LD_H

// PTX ISA 9.5 Section 9.7.8 constant-memory scalar, .v2, .v4, and .b128 load
// helpers (all 39 ptxas sm_121a-accepted ld.const forms; 6 >128-bit vector
// loads and all 15 st.const stores fail closed).

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace emu::ptx::const_ld {

template <class T, unsigned N>
struct Vec {
  T v[N];
};

template <unsigned Width>
using Elem = std::conditional_t<
    Width == 1, uint8_t,
    std::conditional_t<Width == 2, uint16_t,
                       std::conditional_t<Width == 4, uint32_t, uint64_t>>>;

inline const void* resolve_const(uint64_t caddr, size_t total_bytes) {
  if ((caddr & (total_bytes - 1u)) != 0u) {
    ::emu::stop("ptx const ld: misaligned constant address");
  }
  if (total_bytes - 1u > UINT64_MAX - caddr) {
    ::emu::stop("ptx const ld: constant address overflow");
  }
  const uint64_t g_start = ::emu::ptx::Region::generic(
      ::emu::ptx::Space::constant, caddr, "ptx const ld: unbound or invalid constant address");
  const uint64_t g_end = ::emu::ptx::Region::generic(
      ::emu::ptx::Space::constant, caddr + total_bytes - 1u,
      "ptx const ld: out-of-bounds constant access");
  if (g_end < g_start || g_end - g_start != total_bytes - 1u) {
    ::emu::stop("ptx const ld: out-of-bounds constant access");
  }
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(g_start));
}

template <class Reg, unsigned Width, unsigned N, bool Signed>
inline Vec<Reg, N> load(uint64_t caddr) {
  constexpr size_t total_bytes = size_t(Width) * N;
  const void* src = resolve_const(caddr, total_bytes);
  Vec<Reg, N> out{};
  if constexpr (Width == sizeof(Reg)) {
    memcpy(out.v, src, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    memcpy(raw, src, total_bytes);
    constexpr uint64_t sign_bit = uint64_t(1) << (8u * Width - 1u);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = raw[i];
      out.v[i] = static_cast<Reg>(Signed ? ((v ^ sign_bit) - sign_bit) : v);
    }
  }
  return out;
}

}  // namespace emu::ptx::const_ld

#endif  // CUDA_EMU_PTX_CONST_LD_H
