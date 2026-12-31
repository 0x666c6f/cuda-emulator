// SPDX-License-Identifier: Apache-2.0
/* ptx_generic.h — atomics, loads and stores at generic addresses with an order and a scope, as cuda::atomic has them. The numbers are those of atomics.h: an f32 sum in global memory takes
 * subnormal numbers as zeros, and one in shared memory does not. A cluster counts as the device. tools/inline_ptx.py writes the calls. */
#ifndef CUDA_EMU_PTX_GENERIC_H
#define CUDA_EMU_PTX_GENERIC_H

namespace emu::ptx::generic {
enum class Order { relaxed, acquire, release, acq_rel };
enum class Scope { cta, cluster, gpu, sys };

template <class To, class From>
inline To same(From v) {
  static_assert(sizeof(To) == sizeof(From), "a register of the size that the instruction has");
  To to;
  memcpy(static_cast<void*>(&to), &v, sizeof to);
  return to;
}
[[noreturn]] inline void refuse(const char* opcode, const char* why) {
  char text[160];
  snprintf(text, sizeof text, "%s: %s", opcode, why);
  stop(text);
}
template <class T>
inline T* word(const char* opcode, uint64_t address, bool atomic, bool write) {
  if (!B.cur || B.cur->state != RUN) refuse(opcode, "outside a running lane");
  if (!address || address % sizeof(T)) refuse(opcode, "a null or misaligned address");
  if (!Region::can_access(address, sizeof(T), write)) refuse(opcode, "address binding");
  if (atomic && in_local(reinterpret_cast<const void*>(address))) refuse(opcode, "local memory has no atomics");
  if (write && touches(address, sizeof(T), B.weights, B.weight_bytes)) refuse(opcode, "read-only weights");
  if (touches(address, sizeof(T), B.sm, B.sm_cap) && (B.sm_size < sizeof(T) || address - uintptr_t(B.sm) > B.sm_size - sizeof(T))) refuse(opcode, "outside the shared memory of the launch");
  return reinterpret_cast<T*>(address);
}
/* What is before a release stays before it, and what is behind an acquire behind it. */
template <Order O, Scope S, class F>
inline auto ordered(F access) {
  if constexpr (O == Order::release || O == Order::acq_rel) fence(S != Scope::cta);
  auto old = access();
  if constexpr (O == Order::acquire || O == Order::acq_rel) fence(S != Scope::cta);
  return old;
}

/* A lane that reads the same again and again waits for another one, also by atomics that change nothing, such as an exchange for a lock that is taken. */
template <class T>
inline T looked(const T* at, T old, bool changed = false) {
  uint64_t v[2] = {};
  memcpy(v, &old, sizeof old);
  polled(reinterpret_cast<uint64_t>(at), changed ? ~v[0] : v[0] ^ v[1] * 31);
  return old;
}

#ifdef CUDA_EMU_ATOMICS
template <Scope S>
inline constexpr auto level = S == Scope::cta ? atomics::BLOCK : S == Scope::sys ? atomics::SYSTEM : atomics::DEVICE;
template <class T>
inline bool changes(const T* at, const T& old) {  // no other lane runs in between, and the race check is not to see it
  T now;
  atomic_old(at, &now, sizeof now);
  return memcmp(&now, &old, sizeof old) != 0;
}
#define CUDA_EMU_GENERIC(name, call)                                                             \
  template <class T, Order O, Scope S, class R>                                                  \
  inline R name(const char* opcode, uint64_t address, R value) {                                 \
    T* const at = word<T>(opcode, address, true, true);                                          \
    const T v = same<T>(value), old = ordered<O, S>([&] { return atomics::call<level<S>>(opcode, at, v); }); \
    return same<R>(looked(at, old, changes(at, old)));                                           \
  }
CUDA_EMU_GENERIC(min, min)
CUDA_EMU_GENERIC(max, max)
CUDA_EMU_GENERIC(inc, inc)
CUDA_EMU_GENERIC(dec, dec)
CUDA_EMU_GENERIC(bit_and, bit_and)
CUDA_EMU_GENERIC(bit_or, bit_or)
CUDA_EMU_GENERIC(bit_xor, bit_xor)
#undef CUDA_EMU_GENERIC
/* A shared FP64 sum is an add and a CAS on a GB10, and the assembler may swap the operands of the add. Of two
 * NaNs whose quiet forms differ it then keeps either one, so that stops before the store. */
template <class T, Order O, Scope S, class R>
inline R add(const char* opcode, uint64_t address, R value) {
  T* const at = word<T>(opcode, address, true, true);
  const T v = same<T>(value);
  const T old = ordered<O, S>([&] {
    if constexpr (std::is_same_v<T, double>) {
      if (::emu::cluster_shared(at, false))
        return atomics::update<level<S>>(opcode, at, [&](double was) {
          constexpr uint64_t quiet = 1ull << 51;
          if (was != was && v != v && (same<uint64_t>(was) | quiet) != (same<uint64_t>(v) | quiet))
            refuse(opcode, "assembler-dependent shared FP64 NaN payload");
          return atomics::sum(true, was, v);
        });
    }
    return atomics::add<level<S>>(opcode, at, v);
  });
  return same<R>(looked(at, old, changes(at, old)));
}
template <class T, Order O, Scope S, class R>
inline R exch(const char* opcode, uint64_t address, R value) {
  T* const at = word<T>(opcode, address, true, true);
  const T old = ordered<O, S>([&] {
    T was;
    if constexpr (sizeof(T) == 16) atomics::swap_128<level<S>>(opcode, at, nullptr, &value, &was);
    else was = atomics::exch<level<S>>(opcode, at, same<T>(value));
    return was;
  });
  return same<R>(looked(at, old, changes(at, old)));
}
template <class T, Order O, Scope S, class R>
inline R cas(const char* opcode, uint64_t address, R compare, R value) {
  T* const at = word<T>(opcode, address, true, true);
  const T old = ordered<O, S>([&] {
    T was;
    if constexpr (sizeof(T) == 16) atomics::swap_128<level<S>>(opcode, at, &compare, &value, &was);
    else was = atomics::cas<level<S>>(opcode, at, same<T>(compare), same<T>(value));
    return was;
  });
  return same<R>(looked(at, old, changes(at, old)));
}
#else
#define CUDA_EMU_GENERIC_OFF(name)                                                     \
  template <class T, Order O, Scope S, class R>                                        \
  [[noreturn]] inline R name(const char* opcode, uint64_t, R) { refuse(opcode, "requires CUDA_EMU_ATOMICS"); }
CUDA_EMU_GENERIC_OFF(add)
CUDA_EMU_GENERIC_OFF(min)
CUDA_EMU_GENERIC_OFF(max)
CUDA_EMU_GENERIC_OFF(inc)
CUDA_EMU_GENERIC_OFF(dec)
CUDA_EMU_GENERIC_OFF(bit_and)
CUDA_EMU_GENERIC_OFF(bit_or)
CUDA_EMU_GENERIC_OFF(bit_xor)
CUDA_EMU_GENERIC_OFF(exch)
#undef CUDA_EMU_GENERIC_OFF
template <class T, Order O, Scope S, class R>
[[noreturn]] inline R cas(const char* opcode, uint64_t, R, R) { refuse(opcode, "requires CUDA_EMU_ATOMICS"); }
#endif

/* A register may be wider than what it gets: a signed number keeps its sign, and other bits come with zeros. */
template <class T, Order O, Scope S, class R>
inline R load(const char* opcode, uint64_t address) {
  static_assert(sizeof(R) >= sizeof(T));
  // 16 bytes are read with a read-modify-write, so they need memory that may be written.
  const T* const at = word<T>(opcode, address, false, sizeof(T) == 16);
  const T v = ordered<O, S>([&] {
    T v;
    if constexpr (sizeof(T) == 16) {
      atomic_old(at, &v, 16), atomic_new(const_cast<T*>(at), nullptr, 16, 1, S == Scope::cta);
    } else {
      if constexpr (S == Scope::cta) block_atomic();
      __atomic_load(at, &v, __ATOMIC_RELAXED);
    }
    return v;
  });
  looked(at, v);
  if constexpr (sizeof(R) == sizeof(T)) return same<R>(v);
  else return R(v);
}
template <class T, Order O, Scope S, class R>
inline void store(const char* opcode, uint64_t address, R value) {
  static_assert(sizeof(R) >= sizeof(T));
  T* const at = word<T>(opcode, address, false, true);
  T v;
  memcpy(static_cast<void*>(&v), &value, sizeof v);  // the low bytes
  ordered<O, S>([&] {
    if constexpr (sizeof(T) == 16) {
      T old;
      atomic_old(at, &old, 16), atomic_new(at, &v, 16, 1, S == Scope::cta);
    } else {
      if constexpr (S == Scope::cta) block_atomic();
      __atomic_store(at, &v, __ATOMIC_RELAXED);
    }
    return 0;
  });
}
}  // namespace emu::ptx::generic
#endif
