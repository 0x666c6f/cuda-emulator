// SPDX-License-Identifier: Apache-2.0
// Integer reference for binary16, bfloat16 and binary32, with a single
// round to nearest, ties to even. Does not include emulator headers.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define BOTH __host__ __device__ __forceinline__
#else
#define BOTH inline
#endif

namespace reference {
using U = uint32_t;
using Wide = unsigned long long;

template <unsigned M, unsigned E, bool Flush = false>
BOTH U add(U x, U y) {
  constexpr U sign = 1u << (M + E), hidden = 1u << M, inf = sign - hidden;
  U a = x & (sign - 1), b = y & (sign - 1);
  if (a > inf || b > inf) return sign - 1;
  if (a == inf && b == inf && x != y) return sign - 1;
  if (a == inf || b == inf) return a == inf ? x : y;
  if constexpr (Flush) {
    if (a < hidden) a = 0;
    if (b < hidden) b = 0;
  }
  if (!a && !b) return x & y & sign;
  if (a == b && ((x ^ y) & sign)) return 0;
  U top = a < b ? b : a, tail = a < b ? a : b;
  const U negative = (a < b ? y : x) & sign;
  const int e = int(top >= hidden ? top >> M : 1);
  int f = int(tail >= hidden ? tail >> M : 1);
  // Even at a power of two, a difference of M + 3 or more
  // puts the smaller magnitude strictly below half a step.
  if (!tail || e - f >= int(M + 3)) return negative | top;
  const Wide A = Wide((top & (hidden - 1)) + (top >= hidden ? hidden : 0)) << (e - f);
  const Wide B = (tail & (hidden - 1)) + (tail >= hidden ? hidden : 0);
  Wide mag = (x ^ y) & sign ? A - B : A + B;
  if (!mag) return 0;
  int excess = 63 - __builtin_clzll(mag) - int(M);
  if (excess < 0) {
    const int left = f - 1 < -excess ? f - 1 : -excess;
    mag <<= left;
    f -= left;
  } else if (excess > 0) {
    const Wide step = Wide(1) << excess;
    const Wide q = mag >> excess, r = mag & (step - 1);
    mag = q + (r * 2 > step || (r * 2 == step && (q & 1)));
    f += excess;
  }
  const Wide result = (Wide(f - 1) << M) + mag;
  if (Flush && result < hidden) return negative;
  return negative | (result >= inf ? inf : U(result));
}
}  // namespace reference
#undef BOTH
