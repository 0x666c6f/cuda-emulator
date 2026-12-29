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
  const uint64_t n = unlike(from, to);
  printf("%u types, %u ways, %llu bytes unlike a plain copy\n", kTypes, kWays, (unsigned long long)n);
  return n != 0;
}
