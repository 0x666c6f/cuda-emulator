// SPDX-License-Identifier: Apache-2.0
// __stcg, __stcs, __stwb and __stwt of each vector that CUDA declares them for, each to a place of its own between guards. One source for nvcc and for the emulator.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>
#define TYPES(f)                                                                                                                                      \
  f(char2) f(char4) f(uchar2) f(uchar4) f(short2) f(short4) f(ushort2) f(ushort4) f(int2) f(int4) f(uint2) f(uint4) f(longlong2) f(ulonglong2)        \
  f(float2) f(float4) f(double2) f(__half2) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kTypes = 0 TYPES(COUNT), kStores = 4, kLanes = 32, kCell = 64, kFrom = 16 * kLanes, kOut = kTypes * kStores * kLanes * kCell;
constexpr uint8_t kGuard = 0xA5;

template <class T>
__device__ void store(uint32_t way, void* to, const void* from) {
  T* const p = static_cast<T*>(to);
  const T v = *static_cast<const T*>(from);
  if (way == 0) __stcg(p, v);
  if (way == 1) __stcs(p, v);
  if (way == 2) __stwb(p, v);
  if (way == 3) __stwt(p, v);
}
#if defined(NARROW) || defined(WIDE)  // the controls: a store of half or of twice the bytes to the same place. Twice only where the address allows it, and all inside of the cell
template <uint32_t BYTES> struct Of;
template <> struct Of<1> { typedef unsigned char type; };
template <> struct Of<2> { typedef uchar2 type; };
template <> struct Of<4> { typedef uchar4 type; };
template <> struct Of<8> { typedef uint2 type; };
template <> struct Of<16> { typedef uint4 type; };
#endif
template <class T>
__device__ void one(uint32_t way, uint32_t lane, uint8_t* cell, const uint8_t* from) {
  uint8_t* const to = cell + 16 + lane % (16 / sizeof(T)) * sizeof(T);  // every place that is aligned to the size, not only those aligned to 16
#if defined(NARROW)
  store<typename Of<sizeof(T) / 2>::type>(way, to, from);
#elif defined(WIDE)
  constexpr uint32_t twice = sizeof(T) < 16 ? 2 * sizeof(T) : 16;
  if ((16 + lane % (16 / sizeof(T)) * sizeof(T)) % twice == 0) store<typename Of<twice>::type>(way, to, from);
  else store<T>(way, to, from);
#else
  store<T>(way, to, from);
#endif
}
__global__ void stores(const uint8_t* from, uint8_t* out) {
  const uint32_t type = blockIdx.x / kStores, way = blockIdx.x % kStores, lane = threadIdx.x;
  uint8_t* const cell = out + (blockIdx.x * kLanes + lane) * kCell;
  uint32_t t = 0;
#define STORE(T) if (type == t++) one<T>(way, lane, cell, from + 16 * lane);
  TYPES(STORE)
}
/* 16 bytes for each lane, none of them that of a guard: zeros, ones, numbers of 16, 32 and 64 bits that are -0 or a signaling NaN, and the rest mixed. */
inline void fill(uint8_t* from) {
  for (uint32_t i = 0; i < kFrom; ++i) from[i] = uint8_t(((i / 2 + 1) * 0x9E3779B97F4A7C15ull) >> (i % 2 ? 47 : 21));
  const uint64_t same[] = {0, ~0ull, 0x8000800080008000ull, 0x8000000080000000ull, 0x8000000000000000ull, 0x7C017C017C017C01ull, 0x7F817F817F817F81ull, 0x7F8000017F800001ull, 0xFF800001FF800001ull, 0x7FF0000000000001ull};
  for (uint32_t l = 0; l < sizeof same / 8; ++l) for (int half = 0; half < 2; ++half) memcpy(from + 16 * (3 * l + 1) + 8 * half, same + l, 8);
  for (uint32_t i = 0; i < kFrom; ++i) if (from[i] == kGuard) from[i] = 0x5A;
}
