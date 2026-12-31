/* nv_atomics.h — the __nv_atomic functions of nvcc, with an order and a scope, for the emulator. CUDA_EMU_ATOMICS makes cuda_builtins.h include it.
 *
 * nvcc knows them without a header. What each becomes is that of nvcc 13.5 for sm_121: CONSUME is ACQUIRE, SEQ_CST is a fence.sc before an access that acquires, or releases
 * if it is a store, and a compare_exchange has its two orders together, also where it fails. THREAD is BLOCK. An order changes no value here: the race check follows it.
 * nvcc wants the order and the scope as literals. A host compiler cannot ask for that, so a number that is none, or an order that the function does not have, stops the launch. */
#ifndef CUDA_EMU_NV_ATOMICS_H
#define CUDA_EMU_NV_ATOMICS_H

#include "arith.h"
#include "atomics.h"

#define __CUDACC_DEVICE_ATOMIC_BUILTINS__ 1

enum { __NV_ATOMIC_RELAXED, __NV_ATOMIC_CONSUME, __NV_ATOMIC_ACQUIRE, __NV_ATOMIC_RELEASE, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_SEQ_CST };
enum { __NV_THREAD_SCOPE_THREAD, __NV_THREAD_SCOPE_BLOCK, __NV_THREAD_SCOPE_CLUSTER, __NV_THREAD_SCOPE_DEVICE, __NV_THREAD_SCOPE_SYSTEM };

namespace emu::nv_atomics {
template <class T> struct Is { using type = T; };
template <class T> using Same = typename Is<T>::type;  // converts to the type of the word, as in CUDA

struct alignas(16) Wide { uint64_t halves[2]; };
template <size_t N> struct Of { static_assert(N == 1, "the generic __nv_atomic functions take objects of 1, 2, 4, 8 and 16 bytes"); using type = uint8_t; };
template <> struct Of<2> { using type = uint16_t; };
template <> struct Of<4> { using type = uint32_t; };
template <> struct Of<8> { using type = uint64_t; };
template <> struct Of<16> { using type = Wide; };
template <class T> using Bits = typename Of<sizeof(T)>::type;
template <class To, class From>
To copy(const From& v) {
  static_assert(sizeof(To) == sizeof(From), "a copy of bits");
  To r;
  memcpy(static_cast<void*>(&r), static_cast<const void*>(&v), sizeof r);
  return r;
}
inline bool same(const Wide& a, const Wide& b) { return a.halves[0] == b.halves[0] && a.halves[1] == b.halves[1]; }

template <class T> constexpr bool kInt128 = std::is_same_v<T, __int128> || std::is_same_v<T, unsigned __int128>;
template <class T> constexpr bool kWhole = (std::is_integral_v<T> && !std::is_same_v<T, bool>) || kInt128<T>;
template <class T> constexpr bool kNumber = kWhole<T> || std::is_same_v<T, float> || std::is_same_v<T, double>;
template <class T> constexpr bool kLogic = kWhole<T> || std::is_enum_v<T>;

struct How {
  uint32_t scope;  // 0 the block, 1 the cluster, 2 all
  int order;       // of the access: relaxed, acquire, release or both
};
/* Checks the call, and does the fence of a SEQ_CST. `without` has a bit for each order that the function does not have. */
template <class B>
How begin(const char* name, const B* word, int order, int scope, uint32_t without, bool load = false, bool store = false) {
  const auto refuse = [name](const char* why) {
    char text[112];
    snprintf(text, sizeof text, "%s %s", name, why);
    stop(text);
  };
  if (order < 0 || order > __NV_ATOMIC_SEQ_CST) refuse("has an order that is none");
  if (without >> order & 1u) refuse("does not have this order");
  if (scope < 0 || scope > __NV_THREAD_SCOPE_SYSTEM) refuse("has a scope that is none");
  atomics::check(name, word, load);
  if (in_local(word)) refuse("in local memory, where a device has no atomic");
  const uint32_t s = scope <= __NV_THREAD_SCOPE_BLOCK ? 0u : scope == __NV_THREAD_SCOPE_CLUSTER ? 1u : 2u;
  if (order == __NV_ATOMIC_SEQ_CST) ordered_fence(s, true, true), order = store ? __NV_ATOMIC_RELEASE : __NV_ATOMIC_ACQUIRE;
  if (order == __NV_ATOMIC_CONSUME) order = __NV_ATOMIC_ACQUIRE;
  return {s, order};
}
constexpr uint32_t kNoLoad = 1u << __NV_ATOMIC_RELEASE | 1u << __NV_ATOMIC_ACQ_REL;
constexpr uint32_t kNoStore = 1u << __NV_ATOMIC_CONSUME | 1u << __NV_ATOMIC_ACQUIRE | 1u << __NV_ATOMIC_ACQ_REL;

/* What a load found, for emu::polled: the same word with the same bits again and again is a wait. */
template <class B>
inline void polled(const void* word, const B& found) {
  unsigned char bytes[sizeof found];
  memcpy(bytes, &found, sizeof found);
  uint64_t sum = 0;
  for (unsigned char b : bytes) sum = sum * 0x100000001B3u ^ b;
  ::emu::polled(uint64_t(uintptr_t(word)), sum);
}
/* Up to 64 bits by the compiler's own, so that a thread of the host can take part. The race check only hears of an order that is a constant. */
template <class B>
B get(const B* word, How how) {
  B old;
  if constexpr (sizeof(B) == 16) {
    atomic_old(word, &old, sizeof old);
    atomic_put(const_cast<B*>(word), nullptr, sizeof old, how.scope, how.order == __NV_ATOMIC_RELAXED ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE, false);
  } else {
    atomic_scope(how.scope);
    old = how.order == __NV_ATOMIC_RELAXED ? __atomic_load_n(word, __ATOMIC_RELAXED) : __atomic_load_n(word, __ATOMIC_ACQUIRE);
  }
  return old;
}
template <class B>
void put(B* word, B value, How how) {
  if constexpr (sizeof(B) == 16) atomic_put(word, &value, sizeof value, how.scope, how.order == __NV_ATOMIC_RELAXED ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, true);
  else {
    atomic_scope(how.scope);
    if (how.order == __NV_ATOMIC_RELAXED) __atomic_store_n(word, value, __ATOMIC_RELAXED);
    else __atomic_store_n(word, value, __ATOMIC_RELEASE);
  }
}
/* Gives what was there to `want`. One that finds another value writes nothing. */
template <class B>
bool cas(B* word, B& want, B value, How how) {
  if constexpr (sizeof(B) == 16) {
    static constexpr int kOrders[] = {__ATOMIC_RELAXED, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __ATOMIC_RELEASE, __ATOMIC_ACQ_REL};
    B old;
    atomic_old(word, &old, sizeof old);
    const bool writes = same(old, want);
    atomic_put(word, writes ? &value : nullptr, sizeof value, how.scope, kOrders[how.order], false);
    want = old;
    return writes;
  } else {
    atomic_scope(how.scope);
    switch (how.order) {
      case __NV_ATOMIC_RELAXED: return __atomic_compare_exchange_n(word, &want, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
      case __NV_ATOMIC_ACQUIRE: return __atomic_compare_exchange_n(word, &want, value, false, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE);
      case __NV_ATOMIC_RELEASE: return __atomic_compare_exchange_n(word, &want, value, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
      default: return __atomic_compare_exchange_n(word, &want, value, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }
  }
}
/* `next` gives the new value from the old one. */
template <class T, class F>
T change(const char* name, T* address, int order, int scope, F next) {
  using B = Bits<T>;
  B* const word = reinterpret_cast<B*>(address);
  const How how = begin(name, word, order, scope, 0u);
  B old;
  if constexpr (sizeof(B) == 16) atomic_old(word, &old, sizeof old);
  else old = get(word, {how.scope, __NV_ATOMIC_RELAXED});
  while (!cas(word, old, copy<B>(next(copy<T>(old))), how)) {}
  return copy<T>(old);
}

/* add on float and double is one instruction of the memory, which adds as atomicAdd does. Of sub, min and max nvcc makes a loop with the ones of the lane. */
template <class T>
T plus(bool shared, T a, T b) {
  if constexpr (kInt128<T>) return T((unsigned __int128)a + (unsigned __int128)b);
  else if constexpr (kWhole<T>) return T(uint64_t(a) + uint64_t(b));
  else return atomics::sum(shared, a, b);
}
template <class T>
T minus(T a, T b) {
  if constexpr (kInt128<T>) return T((unsigned __int128)a - (unsigned __int128)b);
  else if constexpr (kWhole<T>) return T(uint64_t(a) - uint64_t(b));
  else if constexpr (std::is_same_v<T, float>) return add_rn(a, -b);
  else return b != b ? atomics::quiet(b) : atomics::sum(true, a, -b);  // of two NaNs the second, where the memory's add has the first
}
/* A NaN gives the other number, and -0 lies below 0. Of two NaNs comes the one that FP32 makes, and for FP64 the second one, quiet. */
template <class T>
T extreme(T a, T b, bool least) {
  if constexpr (std::is_floating_point_v<T>) {
    if (a != a && b != b) {
      if constexpr (sizeof(T) == 4) return result(b);
      else return atomics::quiet(b);
    }
    if (a != a) return b;
    if (b != b) return a;
    if (a == b) return bool(copysign(1.0, double(a)) < 0.0) == least ? a : b;
  }
  return (a < b) == least ? a : b;
}
template <class T, class F>
T logic(T a, T b, F f) {
  if constexpr (kInt128<T>) return T(f((unsigned __int128)a, (unsigned __int128)b));
  else return T(f(uint64_t(a), uint64_t(b)));
}
}  // namespace emu::nv_atomics

static inline void __nv_atomic_thread_fence(int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  if (order <= __NV_ATOMIC_RELAXED || order > __NV_ATOMIC_SEQ_CST) emu::stop("__nv_atomic_thread_fence does not have this order");
  if (scope < 0 || scope > __NV_THREAD_SCOPE_SYSTEM) emu::stop("__nv_atomic_thread_fence has a scope that is none");
  emu::ordered_fence(scope <= __NV_THREAD_SCOPE_BLOCK ? 0u : scope == __NV_THREAD_SCOPE_CLUSTER ? 1u : 2u, order != __NV_ATOMIC_RELEASE, order >= __NV_ATOMIC_RELEASE);
}

/* The generic ones take any object of such a size that is copied bit by bit. Those ending in _n take whole numbers. */
#define CUDA_EMU_NV_OBJECT(T) \
  static_assert(!std::is_const_v<T> && !std::is_volatile_v<T> && std::is_trivially_copyable_v<T>, "an __nv_atomic function takes a word that can be written and copied")
#define CUDA_EMU_NV_WHOLE(T) \
  static_assert(emu::nv_atomics::kWhole<T> || std::is_same_v<T, bool>, "the __nv_atomic load, store, exchange and compare_exchange that end in _n take whole numbers")

template <class T>
static inline void __nv_atomic_load(T* address, emu::nv_atomics::Same<T>* ret, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_OBJECT(T);
  const auto word = reinterpret_cast<const emu::nv_atomics::Bits<T>*>(address);
  const auto old = emu::nv_atomics::get(word, emu::nv_atomics::begin("__nv_atomic_load", word, order, scope, emu::nv_atomics::kNoLoad, true));
  emu::nv_atomics::polled(word, old);  // a load in a loop that waits gives the others a turn
  memcpy(static_cast<void*>(ret), &old, sizeof old);
}
template <class T>
static inline T __nv_atomic_load_n(T* address, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_WHOLE(T);
  T old;
  __nv_atomic_load(address, &old, order, scope);
  return old;
}
template <class T>
static inline void __nv_atomic_store(T* address, emu::nv_atomics::Same<T>* val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_OBJECT(T);
  const auto word = reinterpret_cast<emu::nv_atomics::Bits<T>*>(address);
  const auto value = emu::nv_atomics::copy<emu::nv_atomics::Bits<T>>(*val);
  emu::nv_atomics::put(word, value, emu::nv_atomics::begin("__nv_atomic_store", word, order, scope, emu::nv_atomics::kNoStore, false, true));
}
template <class T>
static inline void __nv_atomic_store_n(T* address, emu::nv_atomics::Same<T> val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_WHOLE(T);
  __nv_atomic_store(address, &val, order, scope);
}
template <class T>
static inline void __nv_atomic_exchange(T* address, emu::nv_atomics::Same<T>* val, emu::nv_atomics::Same<T>* ret, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_OBJECT(T);
  using B = emu::nv_atomics::Bits<T>;
  const B value = emu::nv_atomics::copy<B>(*val);
  const B old = emu::nv_atomics::change("__nv_atomic_exchange", reinterpret_cast<B*>(address), order, scope, [&](B) { return value; });
  if (!memcmp(&old, &value, sizeof old)) emu::nv_atomics::polled(address, old);  // one that changes nothing is a load
  memcpy(static_cast<void*>(ret), &old, sizeof old);
}
template <class T>
static inline T __nv_atomic_exchange_n(T* address, emu::nv_atomics::Same<T> val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_WHOLE(T);
  T old;
  __nv_atomic_exchange(address, &val, &old, order, scope);
  return old;
}
/* It never fails for no reason, so `weak` changes nothing. `expected` gets what was there, each time. */
template <class T>
static inline bool __nv_atomic_compare_exchange(T* address, emu::nv_atomics::Same<T>* expected, emu::nv_atomics::Same<T>* desired, bool weak, int success_order, int failure_order,
                                                int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_OBJECT(T);
  (void)weak;
  using B = emu::nv_atomics::Bits<T>;
  if (failure_order < 0 || failure_order > __NV_ATOMIC_SEQ_CST || emu::nv_atomics::kNoLoad >> failure_order & 1u) emu::stop("__nv_atomic_compare_exchange does not have this order where it fails");
  int order = success_order;
  if (failure_order == __NV_ATOMIC_SEQ_CST) order = order < 0 || order > __NV_ATOMIC_SEQ_CST ? order : __NV_ATOMIC_SEQ_CST;
  else if (failure_order != __NV_ATOMIC_RELAXED) order = order == __NV_ATOMIC_RELAXED ? __NV_ATOMIC_ACQUIRE : order == __NV_ATOMIC_RELEASE ? __NV_ATOMIC_ACQ_REL : order;
  B* const word = reinterpret_cast<B*>(address);
  B want = emu::nv_atomics::copy<B>(*expected);
  const B value = emu::nv_atomics::copy<B>(*desired);
  const bool done = emu::nv_atomics::cas(word, want, value, emu::nv_atomics::begin("__nv_atomic_compare_exchange", word, order, scope, 0u));
  if (!done) emu::nv_atomics::polled(word, want);  // one that fails is a load
  memcpy(static_cast<void*>(expected), &want, sizeof want);  // also where it stored, as nvcc does
  return done;
}
template <class T>
static inline bool __nv_atomic_compare_exchange_n(T* address, emu::nv_atomics::Same<T>* expected, emu::nv_atomics::Same<T> desired, bool weak, int success_order, int failure_order,
                                                  int scope = __NV_THREAD_SCOPE_SYSTEM) {
  CUDA_EMU_NV_WHOLE(T);
  return __nv_atomic_compare_exchange(address, expected, &desired, weak, success_order, failure_order, scope);
}

/* Each with the old value for its result, and once more without one. */
#define CUDA_EMU_NV_CHANGE(name, takes, what, next)                                                                                                    \
  template <class T>                                                                                                                                   \
  static inline T __nv_atomic_fetch_##name(T* address, emu::nv_atomics::Same<T> val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {                \
    static_assert(emu::nv_atomics::takes<T>, "__nv_atomic_" #name " takes " what);                                                                     \
    return emu::nv_atomics::change("__nv_atomic_" #name, address, order, scope, [=](T old) { return next; });                                          \
  }                                                                                                                                                    \
  template <class T>                                                                                                                                   \
  static inline void __nv_atomic_##name(T* address, emu::nv_atomics::Same<T> val, int order, int scope = __NV_THREAD_SCOPE_SYSTEM) {                   \
    (void)__nv_atomic_fetch_##name(address, val, order, scope);                                                                                        \
  }
CUDA_EMU_NV_CHANGE(add, kNumber, "whole numbers, float and double", emu::nv_atomics::plus(emu::cluster_shared(address, false), old, val))
CUDA_EMU_NV_CHANGE(sub, kNumber, "whole numbers, float and double", emu::nv_atomics::minus(old, val))
CUDA_EMU_NV_CHANGE(min, kNumber, "whole numbers, float and double", emu::nv_atomics::extreme(old, val, true))
CUDA_EMU_NV_CHANGE(max, kNumber, "whole numbers, float and double", emu::nv_atomics::extreme(old, val, false))
CUDA_EMU_NV_CHANGE(and, kLogic, "whole numbers and enums", emu::nv_atomics::logic(old, val, [](auto a, auto b) { return a & b; }))
CUDA_EMU_NV_CHANGE(or, kLogic, "whole numbers and enums", emu::nv_atomics::logic(old, val, [](auto a, auto b) { return a | b; }))
CUDA_EMU_NV_CHANGE(xor, kLogic, "whole numbers and enums", emu::nv_atomics::logic(old, val, [](auto a, auto b) { return a ^ b; }))
#undef CUDA_EMU_NV_CHANGE
#undef CUDA_EMU_NV_WHOLE
#undef CUDA_EMU_NV_OBJECT

#endif
