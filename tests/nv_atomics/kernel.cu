// SPDX-License-Identifier: Apache-2.0
// The __nv_atomic functions, in one file for nvcc and for the emulator: what each returns and stores for 13 types, in every order and scope, and what is beside the word.
#include <stdint.h>
#include <type_traits>

typedef unsigned __int128 Big;
enum Unscoped : unsigned { kUnscoped = 5 };
template <int N> struct Type;
template <> struct Type<0> { using T = signed char; };
template <> struct Type<1> { using T = unsigned char; };
template <> struct Type<2> { using T = short; };
template <> struct Type<3> { using T = unsigned short; };
template <> struct Type<4> { using T = int; };
template <> struct Type<5> { using T = unsigned; };
template <> struct Type<6> { using T = long long; };
template <> struct Type<7> { using T = unsigned long long; };
template <> struct Type<8> { using T = __int128; };
template <> struct Type<9> { using T = Big; };
template <> struct Type<10> { using T = float; };
template <> struct Type<11> { using T = double; };
template <> struct Type<12> { using T = Unscoped; };
template <class T> constexpr bool kFloats = std::is_same_v<T, float> || std::is_same_v<T, double>;
template <class T> constexpr bool kEnum = std::is_same_v<T, Unscoped>;

enum { TYPES = 13, OPS = 24, WORDS = 5, BLOCKS = 4, THREADS = 128, FEW = 64, SMEM = THREADS * 48, ROUNDS = 4 };
extern __shared__ __align__(16) unsigned char room[];

__device__ inline uint64_t some(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// The first 256 inputs are all pairs of 16 special ones, and the others are any.
template <class T>
__device__ Big special(int i) {
  if constexpr (std::is_same_v<T, float>) {
    const unsigned v[16] = {0, 0x80000000u, 1, 0x80000001u, 0x007FFFFF, 0x00800000, 0x80800000u, 0x3F800000, 0xBF800000u, 0x7F7FFFFF, 0xFF7FFFFFu, 0x7F800000, 0xFF800000u, 0x7FC01234, 0xFFA05678u, 0x33800000};
    return v[i];
  } else if constexpr (std::is_same_v<T, double>) {
    const uint64_t v[16] = {0, 1ull << 63, 1, 1ull << 63 | 1, 0x000FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x8010000000000000ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x7FEFFFFFFFFFFFFFull,
                            0xFFEFFFFFFFFFFFFFull, 0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000001234ull, 0xFFF4000000005678ull, 0x3CA0000000000000ull};
    return v[i];
  } else {
    const Big top = (Big)1 << (8 * sizeof(T) - 1), one = 1;
    const uint64_t v[10] = {0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0x80000000u, 1ull << 63};
    return i < 10 ? (Big)v[i] : i == 10 ? top : i == 11 ? top - one : i == 12 ? top + one : i == 13 ? ~(Big)0 : i == 14 ? ~(Big)1 : ~(Big)0 / 3;
  }
}
template <class T>
__device__ T typed(Big v) {
  T r;
  memcpy(&r, &v, sizeof r);
  return r;
}
template <class T>
__device__ Big raw(T v) {
  Big r = 0;
  memcpy(&r, &v, sizeof v);
  return r;
}

template <int O> constexpr bool kLoads = O != __NV_ATOMIC_RELEASE && O != __NV_ATOMIC_ACQ_REL;
template <int O> constexpr bool kStores = O != __NV_ATOMIC_CONSUME && O != __NV_ATOMIC_ACQUIRE && O != __NV_ATOMIC_ACQ_REL;
// Gives the old value, or for a compare_exchange what is in `expected` behind it. L and W are the orders of the calls that have not all.
template <int F, int O, int S, class T, int L = kLoads<O> ? O : __NV_ATOMIC_ACQUIRE, int W = kStores<O> ? O : __NV_ATOMIC_RELEASE>
__device__ T call(T* p, T v, T compare, bool& done) {
  T old = typed<T>(0);
  if constexpr (!kEnum<T>) {
    if constexpr (F == 0) old = __nv_atomic_fetch_add(p, v, O, S);
    if constexpr (F == 1) old = __nv_atomic_fetch_sub(p, v, O, S);
    if constexpr (F == 2) old = __nv_atomic_fetch_min(p, v, O, S);
    if constexpr (F == 3) old = __nv_atomic_fetch_max(p, v, O, S);
    if constexpr (F == 4) __nv_atomic_add(p, v, O, S);
    if constexpr (F == 5) __nv_atomic_sub(p, v, O, S);
    if constexpr (F == 6) __nv_atomic_min(p, v, O, S);
    if constexpr (F == 7) __nv_atomic_max(p, v, O, S);
  }
  if constexpr (!kFloats<T>) {
    if constexpr (F == 8) old = __nv_atomic_fetch_and(p, v, O, S);
    if constexpr (F == 9) old = __nv_atomic_fetch_or(p, v, O, S);
    if constexpr (F == 10) old = __nv_atomic_fetch_xor(p, v, O, S);
    if constexpr (F == 11) __nv_atomic_and(p, v, O, S);
    if constexpr (F == 12) __nv_atomic_or(p, v, O, S);
    if constexpr (F == 13) __nv_atomic_xor(p, v, O, S);
  }
  if constexpr (F == 14) __nv_atomic_load(p, &old, L, S);
  if constexpr (F == 15) __nv_atomic_store(p, &v, W, S);
  if constexpr (F == 16) __nv_atomic_exchange(p, &v, &old, O, S);
  if constexpr (F == 17 || F == 18) old = compare, done = __nv_atomic_compare_exchange(p, &old, &v, F == 17, O, L, S);
  if constexpr (!kFloats<T> && !kEnum<T>) {
    if constexpr (F == 19) old = __nv_atomic_load_n(p, L, S);
    if constexpr (F == 20) __nv_atomic_store_n(p, v, W, S);
    if constexpr (F == 21) old = __nv_atomic_exchange_n(p, v, O, S);
    if constexpr (F == 22 || F == 23) old = compare, done = __nv_atomic_compare_exchange_n(p, &old, v, F == 22, O, L, S);
  }
  return old;
}

// Each thread has a word of its own among other bytes, in global memory or in shared memory.
template <int N, int F, int O, int S>
__device__ __noinline__ void once(uint64_t* memory, uint64_t* out, int shared, uint64_t seed) {
  using T = typename Type<N>::T;
  const int t = threadIdx.x, me = blockIdx.x * THREADS + t, at = sizeof(T) * (t % (16 / sizeof(T)));
  uint64_t* const cell = shared ? (uint64_t*)room + 6 * t : memory + 6 * me;
  for (int i = 0; i < 6; ++i) cell[i] = some(seed * 16 + i);
  Big a = me < 256 ? special<T>(me / 16) : (Big)some(seed * 16 + 7) << 64 | some(seed * 16 + 6);
  const Big b = me < 256 ? special<T>(me % 16) : (Big)some(seed * 16 + 9) << 64 | some(seed * 16 + 8);
  T* const p = (T*)((unsigned char*)(cell + 2) + at);
  const T value = typed<T>(a);
  memcpy(p, &value, sizeof value);
  const Big compare = F == 18 || F == 23 ? a ^ (Big)1 << (seed % (8 * sizeof(T))) : a;
  bool done = false;
  const Big old = raw(call<F, O, S>(p, typed<T>(b), typed<T>(compare), done));
  bool beside = false;
  for (int i = 0; i < 6; ++i) beside |= (i < 2 || i > 3) && cell[i] != some(seed * 16 + i);
  out[0] = (uint64_t)old, out[1] = (uint64_t)(old >> 64), out[2] = cell[2], out[3] = cell[3], out[4] = done + 2 * beside;
}
template <int N, int F>
__device__ void types(uint64_t* memory, uint64_t* out) {
  const int me = blockIdx.x * THREADS + threadIdx.x;
  for (int shared = 0; shared < 2; ++shared) {
    const uint64_t at = ((uint64_t)(N * OPS + F) * 2 + shared) * BLOCKS * THREADS + me;
    once<N, F, (N + F) % 6, (N + F / 6) % 5>(memory, out + at * WORDS, shared, at + 1);
  }
  if constexpr (F + 1 < OPS) types<N, F + 1>(memory, out);
}
// Every order and scope, on int.
template <int F, int How>
__device__ void orders(uint64_t* memory, uint64_t* out) {
  for (int shared = 0; shared < 2; ++shared) {
    const uint64_t at = ((uint64_t)(F * 30 + How) * 2 + shared) * FEW + threadIdx.x;
    once<4, F, How / 5, How % 5>(memory, out + at * WORDS, shared, at + (1 << 20));
  }
  if constexpr (How < 29) orders<F, How + 1>(memory, out);
}
template <int N>
__global__ void values(uint64_t* memory, uint64_t* out) { types<N, 0>(memory, out); }
template <int F>
__global__ void ordered(uint64_t* memory, uint64_t* out) { orders<F, 0>(memory, out); }

// All threads of all blocks at the same words. None of the sums depends on who comes first, and each number of the count goes to one of them.
struct Common {
  Big wide;
  unsigned long long exclusive;
  double fp64;
  float fp32;
  int count, down, low, high;
  unsigned bits, ones;
  unsigned char bytes[4];
  short halves[2];
  unsigned wrong;
  unsigned seen[BLOCKS * THREADS * ROUNDS / 32];
};
__global__ void together(Common* c) {
  const int me = blockIdx.x * THREADS + threadIdx.x;
  for (int i = 0; i < ROUNDS; ++i) {
    const int turn = __nv_atomic_fetch_add(&c->count, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_or(&c->seen[turn / 32], 1u << turn % 32, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_sub(&c->down, me, __NV_ATOMIC_ACQ_REL);
    __nv_atomic_add(&c->wide, (Big)1 << 64 | 0xFFFFFFFFFFFFFF00ull, __NV_ATOMIC_ACQUIRE);
    __nv_atomic_fetch_xor(&c->exclusive, (unsigned long long)some(me * ROUNDS + i), __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_fetch_add(&c->fp64, 0.5, __NV_ATOMIC_SEQ_CST);
    __nv_atomic_sub(&c->fp32, 0.25f, __NV_ATOMIC_CONSUME, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_min(&c->low, 1000 - me, __NV_ATOMIC_RELAXED);
    __nv_atomic_fetch_max(&c->high, me * i, __NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_and(&c->bits, ~(1u << me % 31), __NV_ATOMIC_RELAXED);
    __nv_atomic_fetch_or(&c->ones, 2u << me % 31, __NV_ATOMIC_ACQ_REL);
    __nv_atomic_fetch_add(&c->bytes[me % 4], (unsigned char)(me % 4 + 1), __NV_ATOMIC_RELAXED);
    __nv_atomic_fetch_sub(&c->halves[me % 2], (short)(me % 2 + 3), __NV_ATOMIC_ACQ_REL);
  }
}
// Pairs of lanes of two blocks. `first` counts a reader that has the flag and not what was written before it, `second` two that both came first.
struct Pairs {
  int data[THREADS], flag[THREADS], x[THREADS], y[THREADS], left[THREADS], right[THREADS];
};
__global__ void messages(Pairs* p, unsigned* wrong) {
  const int t = threadIdx.x;
  if (blockIdx.x == 0) {
    p->data[t] = t + 1;
    __nv_atomic_store_n(&p->flag[t], 1, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_store_n(&p->x[t], 1, __NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
    p->left[t] = 2 + __nv_atomic_load_n(&p->y[t], __NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
  } else {
    if (__nv_atomic_load_n(&p->flag[t], __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) && p->data[t] != t + 1) __nv_atomic_add(wrong, 1u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_store_n(&p->y[t], 1, __NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
    p->right[t] = 2 + __nv_atomic_load_n(&p->x[t], __NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
  }
}
