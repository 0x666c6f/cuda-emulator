// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../rounding/calls.h"

constexpr unsigned samples = 65536, columns = 64;
#ifdef __CUDACC__
#define DM_FN __device__
#define DM_BITS(x) uint64_t(__double_as_longlong(x))
#else
#define DM_FN
#define DM_BITS(x) emu::bits<uint64_t>(x)
#endif

// The first 52 results are in rounding mode order. Then call every default.
DM_FN inline void evaluate(double a, double b, double c, uint64_t p, float x, uint64_t* out) {
  for (int i = 0; i < 4; ++i) {
    const auto m = cudaRoundMode(i);
    *out++ = DM_BITS(dadd(a, b, m));
    *out++ = DM_BITS(dmul(a, b, m));
    *out++ = DM_BITS(dsub(a, b, m));
    *out++ = DM_BITS(fma(a, b, c, m));
    *out++ = uint32_t(double2int(a, m));
    *out++ = double2uint(a, m);
    *out++ = uint64_t(double2ll(a, m));
    *out++ = double2ull(a, m);
    *out++ = DM_BITS(ll2double(p, m));
    *out++ = DM_BITS(ull2double(p, m));
    *out++ = DM_BITS(int2double(int(p), m));
    *out++ = DM_BITS(uint2double(unsigned(p), m));
    *out++ = DM_BITS(float2double(x, m));
  }
  *out++ = DM_BITS(dadd(a, b));
  *out++ = DM_BITS(dmul(a, b));
  *out++ = DM_BITS(dsub(a, b));
  *out++ = uint32_t(double2int(a));
  *out++ = double2uint(a);
  *out++ = uint64_t(double2ll(a));
  *out++ = double2ull(a);
  *out++ = DM_BITS(ll2double(p));
  *out++ = DM_BITS(ull2double(p));
  *out++ = DM_BITS(int2double(int(p)));
  *out++ = DM_BITS(uint2double(unsigned(p)));
  *out++ = DM_BITS(float2double(x));
}
#undef DM_FN
#undef DM_BITS
