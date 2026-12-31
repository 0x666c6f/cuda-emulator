#ifndef CUDA_EMU_PTX_ATOM_GENERIC_H
#define CUDA_EMU_PTX_ATOM_GENERIC_H

// PTX ISA 9.5 Section 9.7.12 plain generic-address atom/red (44 forms) and
// 16-bit atom[.global][.{relaxed,acquire,release,acq_rel}.{cta,gpu,sys}].cas.b16
// (50 forms) = 94 total sm_121a-accepted forms.

#include "cuda_emu.h"
#include "ptx_inline.h"  // Region and shared(); a no-op when ptx_inline.h includes this file
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace emu::ptx::atom_generic {

enum class Op { Add, Min, Max, Inc, Dec, And, Or, Xor, Exch, Cas };
enum class Order { Plain, Relaxed, Acquire, Release, AcqRel };

template <Order Ord>
constexpr int mem_order() {
  if constexpr (Ord == Order::Relaxed) return __ATOMIC_RELAXED;
  if constexpr (Ord == Order::Acquire) return __ATOMIC_ACQUIRE;
  if constexpr (Ord == Order::Release) return __ATOMIC_RELEASE;
  return __ATOMIC_ACQ_REL;
}

template <bool AllowShared>
inline void* resolve_atomic(uint64_t addr, size_t bytes) {
  if (addr == 0u) ::emu::stop("ptx generic atom/red: null address");
  if ((static_cast<uintptr_t>(addr) & (bytes - 1u)) != 0u) {
    ::emu::stop("ptx generic atom/red: misaligned address");
  }
  if (!::emu::ptx::Region::can_atomic_access(addr, static_cast<unsigned>(bytes), AllowShared)) {
    ::emu::stop(AllowShared ? "ptx generic atom/red: forbidden or out-of-bounds address space"
                            : "ptx global/cas16 atom: forbidden or out-of-bounds address space");
  }
  return reinterpret_cast<void*>(static_cast<uintptr_t>(addr));
}

template <Op K, class T, bool Signed, bool AllowShared, Order Ord = Order::Plain>
inline T atom_int(uint64_t addr, T arg1, T arg2 = 0) {
  auto* ptr = static_cast<T*>(resolve_atomic<AllowShared>(addr, sizeof(T)));
  constexpr int mo = mem_order<Ord>();
  constexpr int fail_mo = (Ord == Order::Acquire || Ord == Order::AcqRel || Ord == Order::Plain)
                              ? __ATOMIC_ACQUIRE
                              : __ATOMIC_RELAXED;
  if constexpr (K == Op::Cas) {
    T expected = arg1;
    __atomic_compare_exchange_n(ptr, &expected, arg2, false, mo, fail_mo);
    return expected;
  } else if constexpr (K == Op::Exch) {
    return __atomic_exchange_n(ptr, arg1, mo);
  } else if constexpr (K == Op::Add) {
    return __atomic_fetch_add(ptr, arg1, mo);
  } else if constexpr (K == Op::And) {
    return __atomic_fetch_and(ptr, arg1, mo);
  } else if constexpr (K == Op::Or) {
    return __atomic_fetch_or(ptr, arg1, mo);
  } else if constexpr (K == Op::Xor) {
    return __atomic_fetch_xor(ptr, arg1, mo);
  } else {
    T old = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    for (;;) {
      T next = old;
      if constexpr (K == Op::Min) {
        if constexpr (Signed) {
          using S = std::make_signed_t<T>;
          next = (static_cast<S>(arg1) < static_cast<S>(old)) ? arg1 : old;
        } else {
          next = (arg1 < old) ? arg1 : old;
        }
      } else if constexpr (K == Op::Max) {
        if constexpr (Signed) {
          using S = std::make_signed_t<T>;
          next = (static_cast<S>(arg1) > static_cast<S>(old)) ? arg1 : old;
        } else {
          next = (arg1 > old) ? arg1 : old;
        }
      } else if constexpr (K == Op::Inc) {
        next = (old >= arg1) ? T(0) : T(old + 1);
      } else if constexpr (K == Op::Dec) {
        next = (old == 0 || old > arg1) ? arg1 : T(old - 1);
      }
      if (__atomic_compare_exchange_n(ptr, &old, next, false, mo, __ATOMIC_RELAXED)) {
        return old;
      }
    }
  }
}

template <Op K, class T, bool Signed, bool AllowShared>
inline void red_int(uint64_t addr, T arg1) {
  (void)atom_int<K, T, Signed, AllowShared, Order::Plain>(addr, arg1, T(0));
}

template <bool AllowShared>
inline double atom_f64(uint64_t addr, double arg1) {
  auto* ptr = static_cast<uint64_t*>(resolve_atomic<AllowShared>(addr, sizeof(double)));
  uint64_t old_bits = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  for (;;) {
    double old_d = 0.0;
    memcpy(&old_d, &old_bits, sizeof(double));
    double next_d = old_d + arg1;
    uint64_t next_bits = 0;
    memcpy(&next_bits, &next_d, sizeof(double));
    if (__atomic_compare_exchange_n(ptr, &old_bits, next_bits, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
      return old_d;
    }
  }
}

template <bool AllowShared>
inline void red_f64(uint64_t addr, double arg1) {
  (void)atom_f64<AllowShared>(addr, arg1);
}

}  // namespace emu::ptx::atom_generic

#endif  // CUDA_EMU_PTX_ATOM_GENERIC_H
