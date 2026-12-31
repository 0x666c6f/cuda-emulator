// SPDX-License-Identifier: Apache-2.0
// The kernel of device.cu in the emulator, and what stops.
#define CUDA_EMU_ENABLE_CACHE_HINTS
#define CUDA_EMU_ENABLE_VECTORS
#include "cuda_builtins.h"
#include <cuda_bf16.h>
#include <stdio.h>
#include <vector>
#include "kernel.h"

alignas(16) static uint8_t region[8192], from[4096], to[4096 * kTypes * kWays];

// CUDA's __ldg takes the same types.
template <class T, class = void> struct ReadOnly : std::false_type {};
template <class T> struct ReadOnly<T, std::void_t<decltype(__ldg((const T*)nullptr))>> : std::true_type {};
template <class T, class = void> struct Loads : std::false_type {};
template <class T> struct Loads<T, std::void_t<decltype(__ldcg((const T*)nullptr))>> : std::true_type {};
struct Own { int a, b; };
static_assert(ReadOnly<ushort4>::value && ReadOnly<__nv_bfloat162>::value && !ReadOnly<Own>::value && !ReadOnly<int3>::value && !ReadOnly<bool>::value);
static_assert(Loads<uint2>::value && Loads<half2>::value && Loads<signed char>::value);
static_assert(!Loads<uint3>::value && !Loads<char1>::value && !Loads<long2>::value && !Loads<double3>::value && !Loads<double4_32a>::value && !Loads<bool>::value && !Loads<Own>::value && !Loads<int*>::value && !Loads<long double>::value, "types that CUDA does not take");

// What a template can ask of each name, for 13 pointers to each of the 34 types: 4,420 answers, as nvcc of CUDA 13.5 gave them. No pointer to volatile memory, and no store to const.
#define ASKS(name, answer, ...)                                                                                                                             \
  template <class P, class T, class = void> struct Asks##name { static constexpr bool as_cuda(bool taken) { return !taken; } };                              \
  template <class P, class T> struct Asks##name<P, T, std::void_t<decltype(name(__VA_ARGS__))>> {                                                            \
    static constexpr bool as_cuda(bool taken) { return taken && std::is_same_v<decltype(name(__VA_ARGS__)), answer>; }                                       \
  };
#define LOAD(name) ASKS(name, T, std::declval<P>())
#define STORE(name) ASKS(name, void, std::declval<P>(), std::declval<T>())
LOAD(__ldg) LOAD(__ldca) LOAD(__ldcg) LOAD(__ldcs) LOAD(__ldcv) LOAD(__ldlu) STORE(__stcg) STORE(__stcs) STORE(__stwb) STORE(__stwt)
template <class T, template <class, class, class> class Asks>
constexpr bool pointers(bool to_const) {
  return Asks<T*, T, void>::as_cuda(true) && Asks<T* const, T, void>::as_cuda(true) && Asks<T (&)[4], T, void>::as_cuda(true) && Asks<const T*, T, void>::as_cuda(to_const) &&
         Asks<const T* const, T, void>::as_cuda(to_const) && Asks<const T* volatile, T, void>::as_cuda(to_const) && Asks<const T* __restrict__, T, void>::as_cuda(to_const) &&
         Asks<const T* const&, T, void>::as_cuda(to_const) && Asks<const T (&)[4], T, void>::as_cuda(to_const) && Asks<volatile T*, T, void>::as_cuda(false) &&
         Asks<const volatile T*, T, void>::as_cuda(false) && Asks<volatile T* const, T, void>::as_cuda(false) && Asks<volatile T (&)[4], T, void>::as_cuda(false);
}
template <template <class, class, class> class Asks, class... T>
constexpr bool types(bool to_const) { return sizeof...(T) == 34 && (pointers<T, Asks>(to_const) && ...); }
#define TYPES                                                                                                                                                                       \
  char, signed char, unsigned char, short, unsigned short, int, unsigned, long, unsigned long, long long, unsigned long long, float, double, char2, char4, uchar2, uchar4, short2, short4, \
      ushort2, ushort4, int2, int4, uint2, uint4, longlong2, ulonglong2, float2, float4, double2, __half, __half2, __nv_bfloat16, __nv_bfloat162
static_assert(types<Asks__ldg, TYPES>(true), "a template can ask for __ldg otherwise than in CUDA");
static_assert(types<Asks__ldca, TYPES>(true) && types<Asks__ldcg, TYPES>(true) && types<Asks__ldcs, TYPES>(true) && types<Asks__ldcv, TYPES>(true) && types<Asks__ldlu, TYPES>(true),
              "a template can ask for a load with a hint otherwise than in CUDA");
static_assert(types<Asks__stcg, TYPES>(false) && types<Asks__stcs, TYPES>(false) && types<Asks__stwb, TYPES>(false) && types<Asks__stwt, TYPES>(false),
              "a template can ask for a store with a hint otherwise than in CUDA");
// Pointers that CUDA's functions convert, for each type, as nvcc of CUDA 13.5 takes them: a class that turns into one, one in braces, and one to a type derived from T, which gives a T.
template <class P> struct Holds { __device__ operator P() const; };
template <class T, bool = std::is_class_v<T>> struct Derived { typedef T type; };
template <class T> struct Derived<T, true> { struct type : T {}; };
#define LOADS_CONVERTED(name)                                                                                                                                               \
  template <class T> constexpr bool converts##name = std::is_same_v<decltype(name(std::declval<Holds<const T*>>())), T> && std::is_same_v<decltype(name(std::declval<Holds<T*>>())), T> && \
      std::is_same_v<decltype(name({std::declval<const T*>()})), T> && std::is_same_v<decltype(name(std::declval<const typename Derived<T>::type*>())), T>;
#define STORES_CONVERTED(name)                                                                                                                                              \
  template <class T> constexpr bool converts##name = std::is_void_v<decltype(name(std::declval<Holds<T*>>(), std::declval<T>()))> &&                                          \
      std::is_void_v<decltype(name({std::declval<T*>()}, std::declval<T>()))> && std::is_void_v<decltype(name(std::declval<typename Derived<T>::type*>(), std::declval<T>()))>;
LOADS_CONVERTED(__ldca) LOADS_CONVERTED(__ldcg) LOADS_CONVERTED(__ldcs) LOADS_CONVERTED(__ldcv) LOADS_CONVERTED(__ldlu)
STORES_CONVERTED(__stcg) STORES_CONVERTED(__stcs) STORES_CONVERTED(__stwb) STORES_CONVERTED(__stwt)
template <class... T> constexpr bool all_convert = ((converts__ldca<T> && converts__ldcg<T> && converts__ldcs<T> && converts__ldcv<T> && converts__ldlu<T> &&
                                                     converts__stcg<T> && converts__stcs<T> && converts__stwb<T> && converts__stwt<T>) && ...);
static_assert(all_convert<TYPES>);
// A program that takes another way for volatile memory: it did not compile when the answer was yes.
template <class T> static auto loaded(const volatile T* p, int) -> decltype(__ldcg(p)) { return __ldcg(p); }
template <class T> static T loaded(const volatile T* p, long) { return *p; }

static int stops(const char* what) {
  const auto lane = [&](auto body) { emu::run_grid(1, 32, 64, [&] { if (!threadIdx.x) body(); }); };
  if (!strcmp(what, "cache_hint_host")) __stcg((int*)to, 1);
  if (!strcmp(what, "cache_hint_unaligned")) lane([] { __ldca((const float2*)(from + 4)); });
  if (!strcmp(what, "cache_hint_null")) lane([] { __ldcv((const int*)nullptr); });
  if (!strcmp(what, "cache_hint_shared")) lane([] { __ldcg((const int*)region); });
  if (!strcmp(what, "cache_hint_local")) lane([] { int here = 0; __stwb(&here, 1); });
  if (!strcmp(what, "cache_hint_weights")) emu::weights(from, 64), lane([] { __stwt((int*)from + 15, 1); });
  return 0;
}
int main(int argc, char** argv) {
  emu::shared_region(region, sizeof region);
  if (argc == 2) return stops(argv[1]);
  given(from);
  emu::weights(from, sizeof from);  // which these loads can read
  emu::run_grid(kTypes * kWays, kLanes, 0, [] { hints(from, to); });
  static volatile int seen = 7;
  if (loaded(&seen, 0) != 7) return puts("the way for volatile memory"), 1;
  const uint64_t n = unlike(from, to);
  printf("%u types, %u ways, %llu bytes unlike a plain copy\n", kTypes, kWays, (unsigned long long)n);
  return n != 0;
}
