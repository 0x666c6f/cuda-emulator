// SPDX-License-Identifier: Apache-2.0
// __ldg, and each load and store with a cache hint, for each type that CUDA declares them for. nvcc compiles this file for a GPU, and the host compiler for the emulator.
#pragma once
#include <stdint.h>
#include <string.h>

#define TYPES(f)                                                                                                                                           \
  f(char) f(signed char) f(unsigned char) f(short) f(unsigned short) f(int) f(unsigned int) f(long) f(unsigned long) f(long long) f(unsigned long long)     \
  f(float) f(double) f(char2) f(char4) f(uchar2) f(uchar4) f(short2) f(short4) f(ushort2) f(ushort4) f(int2) f(int4) f(uint2) f(uint4)                     \
  f(longlong2) f(ulonglong2) f(float2) f(float4) f(double2) f(__half) f(__half2) f(__nv_bfloat16) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kTypes = 0 TYPES(COUNT), kWays = 10, kLanes = 256;
#undef COUNT

/* The loads store plainly, and the stores load plainly. */
template <class T>
__device__ void move(uint32_t way, const T* from, T* to) {
  switch (way) {
    case 0: *to = __ldca(from); break;
    case 1: *to = __ldcg(from); break;
    case 2: *to = __ldcs(from); break;
    case 3: *to = __ldcv(from); break;
    case 4: *to = __ldlu(from); break;
    case 5: __stcg(to, *from); break;
    case 6: __stcs(to, *from); break;
    case 7: __stwb(to, *from); break;
    case 8: __stwt(to, *from); break;
    case 9: *to = __ldg(from); break;
  }
}
/* Block b has type b / 10 and way b % 10. Its lanes move the elements 0 to 255 from the start of `from` to its own 4,096 bytes of `to`. */
__global__ void hints(const uint8_t* from, uint8_t* to) {
  const uint32_t type = blockIdx.x / kWays, way = blockIdx.x % kWays, i = threadIdx.x;
  to += 4096 * blockIdx.x;
  uint32_t t = 0;
#define MOVE(T) if (type == t++) move(way, (const T*)from + i, (T*)to + i);
  TYPES(MOVE)
#undef MOVE
}

inline void given(uint8_t* from) {
  for (uint32_t i = 0; i < 4096; ++i) {
    uint64_t x = (i / 2 + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    from[i] = uint8_t(x >> (i % 2 ? 40 : 8));
    if (i % 32 > 27) from[i] = i % 4 == 3 ? 0x7F : i % 4 == 2 ? 0x81 : 1;  // signaling NaNs of float and BF16, and behind them of double
  }
}
/* The bytes that a copy without any hint gives: how many of all are other ones. */
inline uint64_t unlike(const uint8_t* from, const uint8_t* to) {
  uint64_t n = 0;
  uint32_t t = 0;
#define LOOK(T)                                                                                               \
  for (uint32_t way = 0; way < kWays; ++way)                                                                  \
    for (uint32_t i = 0; i < 4096; ++i) n += to[4096 * (t * kWays + way) + i] != (i < kLanes * sizeof(T) ? from[i] : 0); \
  ++t;
  TYPES(LOOK)
#undef LOOK
  return n;
}
