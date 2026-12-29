/* atomics.h — the atomic functions of CUDA's headers on integers, float and double, for the emulator. CUDA_EMU_ATOMICS makes cuda_builtins.h include it.
 * Every one is relaxed. The functions ending in _block hold inside a block: the race check stops at one that another block's access meets. */
#ifndef CUDA_EMU_ATOMICS_H
#define CUDA_EMU_ATOMICS_H

#include "arith.h"
#include "cuda_emu.h"

namespace emu::atomics {
enum Scope { BLOCK, DEVICE, SYSTEM };

/* Where a device takes no atomic, or the test's launch has no memory. */
template <class T>
void check(const char* name, const T* word) {
  const auto refuse = [name](const char* why) {
    char text[96];
    snprintf(text, sizeof text, "%s %s", name, why);
    stop(text);
  };
  const auto& b = B;
  if (!b.cur || b.cur->state != RUN) refuse("outside a running fiber");
  const auto address = reinterpret_cast<uintptr_t>(word);
  if (!word || address % sizeof(T)) refuse("needs an aligned word");
  const auto offset = address - reinterpret_cast<uintptr_t>(b.sm);
  if (offset < b.sm_cap && offset + sizeof(T) > b.sm_size) refuse("outside launch shared memory");
  const auto weights = reinterpret_cast<uintptr_t>(b.weights);
  if (b.weight_bytes && (address - weights < b.weight_bytes || weights - address < sizeof(T))) refuse("to read-only weights");
}

/* `next` gives the new value from the old one. Lanes take turns and there is none in here, so the exchange fails only if another host thread writes the word. */
template <Scope S, class T, class F>
T update(const char* name, T* word, F next) {
  check(name, word);
  if (S == BLOCK) block_atomic();
  T old;
  __atomic_load(word, &old, __ATOMIC_RELAXED);
  for (;;) {
    T value = next(old);
    if (S == BLOCK) block_atomic();
    if (__atomic_compare_exchange(word, &old, &value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return old;
  }
}

/* The sums of a GB10, which are not the same in its two memories. Global memory takes subnormal FP32 numbers as zeros and gives none, and keeps a NaN of FP64 as it is, the added
 * one before the one that was there. Shared memory adds as the instructions do: with subnormal numbers, and of FP64 NaNs the one that was there first, made quiet. */
inline float flushed(float v) { return bits<uint32_t>(v) & 0x7F800000u ? v : bits<float>(bits<uint32_t>(v) & 0x80000000u); }
inline double quiet(double v) { return bits<double>(bits<uint64_t>(v) | 1ull << 51); }
template <class T>
T sum(bool shared, T a, T b) {
  if constexpr (std::is_same_v<T, float>) return shared ? add_rn(a, b) : flushed(add_rn(flushed(a), flushed(b)));
  else if constexpr (std::is_same_v<T, double>) {
    const double s = a + b;
    if (a != a || b != b) return shared ? quiet(a != a ? a : b) : b != b ? b : a;
    return s != s ? bits<double>(0xFFF8000000000000ull) : s;
  }
  else return T(std::make_unsigned_t<T>(a) + std::make_unsigned_t<T>(b));
}
template <Scope S, class T> T add(const char* name, T* w, T v) { return update<S>(name, w, [=, shared = reinterpret_cast<uintptr_t>(w) - reinterpret_cast<uintptr_t>(B.sm) < B.sm_cap](T old) { return sum(shared, old, v); }); }
template <Scope S, class T> T sub(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return T(uint32_t(old) - uint32_t(v)); }); }
template <Scope S, class T> T exch(const char* name, T* w, T v) { return update<S>(name, w, [=](T) { return v; }); }
template <Scope S, class T> T min(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return v < old ? v : old; }); }
template <Scope S, class T> T max(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return v > old ? v : old; }); }
template <Scope S, class T> T inc(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return old >= v ? 0u : old + 1u; }); }
template <Scope S, class T> T dec(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return old == 0u || old > v ? v : old - 1u; }); }
template <Scope S, class T> T bit_and(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return T(old & v); }); }
template <Scope S, class T> T bit_or(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return T(old | v); }); }
template <Scope S, class T> T bit_xor(const char* name, T* w, T v) { return update<S>(name, w, [=](T old) { return T(old ^ v); }); }
/* One that finds another value reads the word and writes nothing. */
template <Scope S, class T>
T cas(const char* name, T* word, T compare, T value) {
  check(name, word);
  if (S == BLOCK) block_atomic();
  __atomic_compare_exchange(word, &compare, &value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return compare;  // the old value, also where it was the same
}
}  // namespace emu::atomics

#define CUDA_EMU_ATOMIC_1(T, name, f, scope) \
  static inline T name(T* address, T val) { return emu::atomics::f<emu::atomics::scope>(#name, address, val); }
#define CUDA_EMU_ATOMIC(T, name, f)                 \
  CUDA_EMU_ATOMIC_1(T, name, f, DEVICE)             \
  CUDA_EMU_ATOMIC_1(T, name##_block, f, BLOCK)      \
  CUDA_EMU_ATOMIC_1(T, name##_system, f, SYSTEM)
#define CUDA_EMU_CAS_1(T, name, scope) \
  static inline T name(T* address, T compare, T val) { return emu::atomics::cas<emu::atomics::scope>(#name, address, compare, val); }
#define CUDA_EMU_CAS(T)                        \
  CUDA_EMU_CAS_1(T, atomicCAS, DEVICE)         \
  CUDA_EMU_CAS_1(T, atomicCAS_block, BLOCK)    \
  CUDA_EMU_CAS_1(T, atomicCAS_system, SYSTEM)
#define CUDA_EMU_WIDE unsigned long long

CUDA_EMU_ATOMIC(int, atomicAdd, add)
CUDA_EMU_ATOMIC(unsigned, atomicAdd, add)
CUDA_EMU_ATOMIC(CUDA_EMU_WIDE, atomicAdd, add)
CUDA_EMU_ATOMIC(float, atomicAdd, add)
CUDA_EMU_ATOMIC(double, atomicAdd, add)
CUDA_EMU_ATOMIC(int, atomicSub, sub)
CUDA_EMU_ATOMIC(unsigned, atomicSub, sub)
CUDA_EMU_ATOMIC(int, atomicExch, exch)
CUDA_EMU_ATOMIC(unsigned, atomicExch, exch)
CUDA_EMU_ATOMIC(CUDA_EMU_WIDE, atomicExch, exch)
CUDA_EMU_ATOMIC(float, atomicExch, exch)
#define CUDA_EMU_ATOMICS_OF(T)         \
  CUDA_EMU_ATOMIC(T, atomicMin, min)   \
  CUDA_EMU_ATOMIC(T, atomicMax, max)   \
  CUDA_EMU_ATOMIC(T, atomicAnd, bit_and) \
  CUDA_EMU_ATOMIC(T, atomicOr, bit_or) \
  CUDA_EMU_ATOMIC(T, atomicXor, bit_xor)
CUDA_EMU_ATOMICS_OF(int)
CUDA_EMU_ATOMICS_OF(unsigned)
CUDA_EMU_ATOMICS_OF(long long)
CUDA_EMU_ATOMICS_OF(CUDA_EMU_WIDE)
CUDA_EMU_ATOMIC(unsigned, atomicInc, inc)
CUDA_EMU_ATOMIC(unsigned, atomicDec, dec)
CUDA_EMU_CAS(int)
CUDA_EMU_CAS(unsigned)
CUDA_EMU_CAS(CUDA_EMU_WIDE)
CUDA_EMU_CAS_1(unsigned short, atomicCAS, DEVICE)

#undef CUDA_EMU_ATOMICS_OF
#undef CUDA_EMU_WIDE
#undef CUDA_EMU_CAS
#undef CUDA_EMU_CAS_1
#undef CUDA_EMU_ATOMIC
#undef CUDA_EMU_ATOMIC_1

#endif
