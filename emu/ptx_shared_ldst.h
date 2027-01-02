#ifndef CUDA_EMU_PTX_SHARED_LDST_H
#define CUDA_EMU_PTX_SHARED_LDST_H

// PTX ISA 9.5 Section 9.7.8 plain and .volatile shared-memory scalar and
// vector (.v2/.v4) load/store helpers for all 312 sm_121a-accepted forms.

#include "cuda_emu.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace emu::ptx::shared_ldst {

template <class T, unsigned N>
struct Vec {
  T v[N];
};

template <unsigned Width>
using Elem = std::conditional_t<
    Width == 1, uint8_t,
    std::conditional_t<Width == 2, uint16_t,
                       std::conditional_t<Width == 4, uint32_t, uint64_t>>>;

inline void* resolve_shared(uint64_t addr, size_t total_bytes, bool displaced) {
  void* p = ::emu::from_shared(addr);
  if (!p) ::emu::stop("ptx shared ld/st: null shared address");
  if ((reinterpret_cast<uintptr_t>(p) & (total_bytes - 1u)) != 0u) {
    ::emu::stop("ptx shared ld/st: misaligned shared address");
  }
  if (displaced) {
    // from_shared also permits a one-past pointer for address conversion.
    // The entire effective access must remain in this CTA's shared memory.
    const auto last = reinterpret_cast<const void*>(uintptr_t(p) + total_bytes - 1);
    if (!::emu::cluster_shared(p, true) || !::emu::cluster_shared(last, true))
      ::emu::stop("ptx shared ld/st: displaced access outside CTA shared memory");
  }
  return p;
}

template <bool Volatile>
inline void raw_read(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
    if (total_bytes == 1) {
      uint8_t v = 0;
      __atomic_load(static_cast<const uint8_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 1);
    } else if (total_bytes == 2) {
      uint16_t v = 0;
      __atomic_load(static_cast<const uint16_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 2);
    } else if (total_bytes == 4) {
      uint32_t v = 0;
      __atomic_load(static_cast<const uint32_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 4);
    } else if (total_bytes == 8) {
      uint64_t v = 0;
      __atomic_load(static_cast<const uint64_t*>(src), &v, __ATOMIC_ACQUIRE);
      memcpy(dst, &v, 8);
    } else {
      const auto* s = static_cast<const uint64_t*>(src);
      uint64_t words[2] = {0, 0};
      __atomic_load(&s[0], &words[0], __ATOMIC_ACQUIRE);
      __atomic_load(&s[1], &words[1], __ATOMIC_ACQUIRE);
      memcpy(dst, words, 16);
    }
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <bool Volatile>
inline void raw_write(void* dst, const void* src, size_t total_bytes) {
  if constexpr (Volatile) {
    if (total_bytes == 1) {
      uint8_t v = 0;
      memcpy(&v, src, 1);
      __atomic_store(static_cast<uint8_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 2) {
      uint16_t v = 0;
      memcpy(&v, src, 2);
      __atomic_store(static_cast<uint16_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 4) {
      uint32_t v = 0;
      memcpy(&v, src, 4);
      __atomic_store(static_cast<uint32_t*>(dst), &v, __ATOMIC_RELEASE);
    } else if (total_bytes == 8) {
      uint64_t v = 0;
      memcpy(&v, src, 8);
      __atomic_store(static_cast<uint64_t*>(dst), &v, __ATOMIC_RELEASE);
    } else {
      uint64_t words[2] = {0, 0};
      memcpy(words, src, 16);
      auto* d = static_cast<uint64_t*>(dst);
      __atomic_store(&d[0], &words[0], __ATOMIC_RELEASE);
      __atomic_store(&d[1], &words[1], __ATOMIC_RELEASE);
    }
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
  } else {
    memcpy(dst, src, total_bytes);
  }
}

template <class Reg, unsigned Width, unsigned N, bool Signed, bool Volatile>
inline Vec<Reg, N> load(uint64_t addr, bool displaced = false) {
  constexpr size_t total_bytes = size_t(Width) * N;
  const void* src = resolve_shared(addr, total_bytes, displaced);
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
inline void store(uint64_t addr, const Reg (&vals)[N], bool displaced = false) {
  constexpr size_t total_bytes = size_t(Width) * N;
  void* dst = resolve_shared(addr, total_bytes, displaced);
  if constexpr (Width == sizeof(Reg)) {
    raw_write<Volatile>(dst, vals, total_bytes);
  } else {
    static_assert(std::is_unsigned_v<Reg> && Width < sizeof(Reg));
    Elem<Width> raw[N]{};
    for (unsigned i = 0; i < N; ++i) raw[i] = static_cast<Elem<Width>>(vals[i]);
    raw_write<Volatile>(dst, raw, total_bytes);
  }
}

}  // namespace emu::ptx::shared_ldst

#endif  // CUDA_EMU_PTX_SHARED_LDST_H
