#ifndef CUDA_EMU_PTX_ATOM_F64_H
#define CUDA_EMU_PTX_ATOM_F64_H

// PTX ISA 9.5 Section 9.7.12 .global/.shared/.shared::cta double-precision
// atom/red .add.f64 (114 ptxas sm_121a-accepted forms: 75 atom + 39 red).

#include "cuda_emu.h"
#include "ptx_inline.h"  // Region and shared(); a no-op when ptx_inline.h includes this file
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace emu::ptx::atom_f64 {

enum class Order { Plain, Relaxed, Acquire, Release, AcqRel };

template <Order Ord>
constexpr int mem_order() {
  if constexpr (Ord == Order::Relaxed) return __ATOMIC_RELAXED;
  if constexpr (Ord == Order::Acquire) return __ATOMIC_ACQUIRE;
  if constexpr (Ord == Order::Release) return __ATOMIC_RELEASE;
  return __ATOMIC_ACQ_REL;
}

template <bool Shared>
inline uint64_t* resolve_f64(uint64_t addr) {
  if constexpr (Shared) {
    uint8_t* p = ::emu::ptx::shared(static_cast<uint32_t>(addr), 8u,
                                    "ptx shared atom/red f64: address outside shared memory");
    if ((reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
      ::emu::stop("ptx shared atom/red f64: misaligned address");
    }
    return reinterpret_cast<uint64_t*>(p);
  } else {
    if (addr == 0u) ::emu::stop("ptx global atom/red f64: null address");
    if ((static_cast<uintptr_t>(addr) & 7u) != 0u) {
      ::emu::stop("ptx global atom/red f64: misaligned address");
    }
    if (!::emu::ptx::Region::can_access(addr, 8u, true)) {
      ::emu::stop("ptx global atom/red f64: forbidden or out-of-bounds address space");
    }
    if (::emu::B.sm && ::emu::B.sm_cap) {
      const uint64_t sm_lo = reinterpret_cast<uintptr_t>(::emu::B.sm);
      const uint64_t sm_hi = sm_lo + ::emu::B.sm_cap;
      if (addr < sm_hi && addr + 8u > sm_lo) {
        ::emu::stop("ptx global atom/red f64: shared address passed to global atomic");
      }
    }
    return reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(addr));
  }
}

template <bool Shared, Order Ord>
inline double atom_add(uint64_t addr, double arg1) {
  uint64_t* ptr = resolve_f64<Shared>(addr);
  constexpr int mo = mem_order<Ord>();
  uint64_t old_bits = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  for (;;) {
    double old_d = 0.0;
    memcpy(&old_d, &old_bits, sizeof(double));
    double next_d = old_d + arg1;
    uint64_t next_bits = 0;
    if (next_d != next_d) {
      // GB10 sm_121a atom/red .add.f64 NaN semantics (identical in global & shared):
      // preserve quietened input NaN payload; fresh NaN (+Inf + -Inf) is 0xfff8000000000000.
      if (old_d != old_d) {
        next_bits = old_bits | 0x0008000000000000ULL;
      } else if (arg1 != arg1) {
        uint64_t arg_bits = 0;
        memcpy(&arg_bits, &arg1, sizeof(double));
        next_bits = arg_bits | 0x0008000000000000ULL;
      } else {
        next_bits = 0xfff8000000000000ULL;
      }
    } else {
      memcpy(&next_bits, &next_d, sizeof(double));
    }
    if (__atomic_compare_exchange_n(ptr, &old_bits, next_bits, false, mo, __ATOMIC_RELAXED)) {
      return old_d;
    }
  }
}

template <bool Shared, Order Ord>
inline void red_add(uint64_t addr, double arg1) {
  (void)atom_add<Shared, Ord>(addr, arg1);
}

}  // namespace emu::ptx::atom_f64

#endif  // CUDA_EMU_PTX_ATOM_F64_H
