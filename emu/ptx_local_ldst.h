#ifndef CUDA_EMU_PTX_LOCAL_LDST_H
#define CUDA_EMU_PTX_LOCAL_LDST_H

// PTX ISA 9.5 Section 9.7.8 plain and .volatile local-memory scalar, vector
// (.v2/.v4), and 128-bit (.b128) load/store helpers for all 156 sm_121a forms.

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace emu::ptx::local_ldst {

template <class T, unsigned N>
struct Vec {
  T v[N];
};

template <unsigned Width>
using Elem = std::conditional_t<
    Width == 1, uint8_t,
    std::conditional_t<Width == 2, uint16_t,
                       std::conditional_t<Width == 4, uint32_t, uint64_t>>>;

inline void* resolve_local(uint64_t addr, size_t total_bytes) {
  void* p = ::emu::from_local(addr);
  if (!p) ::emu::stop("ptx local ld/st: null local address");
  if ((reinterpret_cast<uintptr_t>(p) & (total_bytes - 1u)) != 0u) {
    ::emu::stop("ptx local ld/st: misaligned local address");
  }
  return p;
}

template <bool Volatile>
inline void raw_read(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
    const auto* s = static_cast<const volatile uint8_t*>(src);
    auto* d = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < total_bytes; ++i) d[i] = s[i];
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <bool Volatile>
inline void raw_write(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
    const auto* s = static_cast<const uint8_t*>(src);
    auto* d = static_cast<volatile uint8_t*>(dst);
    for (size_t i = 0; i < total_bytes; ++i) d[i] = s[i];
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <class Reg, unsigned Width, unsigned N, bool Signed, bool Volatile>
inline Vec<Reg, N> load(uint64_t addr) {
  constexpr size_t total_bytes = size_t(Width) * N;
  const void* src = resolve_local(addr, total_bytes);
  Vec<Reg, N> out{};
  if constexpr (Width == sizeof(Reg)) {
    raw_read<Volatile>(out.v, src, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    raw_read<Volatile>(raw, src, total_bytes);
    constexpr uint64_t sign_bit = uint64_t(1) << (8u * Width - 1u);
    for (unsigned i = 0; i < N; ++i) {
      const uint64_t v = raw[i];
      out.v[i] = static_cast<Reg>(Signed ? ((v ^ sign_bit) - sign_bit) : v);
    }
  }
  return out;
}

template <unsigned Width, bool Volatile, class Reg, unsigned N>
inline void store(uint64_t addr, const Reg (&vals)[N]) {
  constexpr size_t total_bytes = size_t(Width) * N;
  void* dst = resolve_local(addr, total_bytes);
  if constexpr (Width == sizeof(Reg)) {
    raw_write<Volatile>(dst, vals, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    for (unsigned i = 0; i < N; ++i) raw[i] = static_cast<Elem<Width>>(vals[i]);
    raw_write<Volatile>(dst, raw, total_bytes);
  }
}

}  // namespace emu::ptx::local_ldst

#endif  // CUDA_EMU_PTX_LOCAL_LDST_H
