// SPDX-License-Identifier: Apache-2.0
// Every function of emu/rounding.h, the ones that production rounds to nearest with, and those that give the bits of a number, called once. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// x, y, z are FP32, u, v, w FP64, p a word of 64 bits. An answer is its bits in one 64-bit number.
#pragma once
#include <stdint.h>

struct Input {
  uint32_t s[4];
  uint64_t d[3], p;
};
inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Zeros, the ends of subnormal and normal numbers, 1 and its neighbors, 3, the ends of the integers and what is beside them, infinity and NaN. Times two for the sign.
inline uint32_t edge32(uint32_t i) {
  const uint32_t e[32] = {0, 1, 0x007FFFFF, 0x00800000, 0x00800001, 0x33800000, 0x33800001, 0x3EFFFFFF, 0x3F000000, 0x3F000001, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x3FC00000, 0x40200000, 0x40400000,
                          0x4B000001, 0x4B7FFFFF, 0x4EFFFFFF, 0x4F000000, 0x4F7FFFFF, 0x4F800000, 0x5EFFFFFF, 0x5F000000, 0x5F7FFFFF, 0x5F800000, 0x7E800000, 0x7F7FFFFF, 0x7F7FFFFE, 0x7F800000, 0x7F800001, 0x7FC00000};
  return e[i % 32] | (i / 32 % 2) << 31;
}
inline uint64_t edge64(uint32_t i) {
  const uint64_t e[32] = {0, 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x3690000000000000, 0x3690000000000001, 0x36A0000000000000, 0x380FFFFFE0000000, 0x380FFFFFF0000000, 0x3FDFFFFFFFFFFFFF,
                          0x3FE0000000000000, 0x3FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x3FF0000010000000, 0x3FF0000010000001, 0x3FF8000000000000, 0x4004000000000000, 0x4008000000000000,
                          0x41DFFFFFFFC00000, 0x41DFFFFFFFE00000, 0x41E0000000000000, 0x41EFFFFFFFE00000, 0x41EFFFFFFFF00000, 0x43DFFFFFFFFFFFFF, 0x43E0000000000000, 0x43EFFFFFFFFFFFFF,
                          0x43F0000000000000, 0x47EFFFFFE0000000, 0x47EFFFFFF0000000, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0x7FF8000000000000};
  return e[i % 32] | uint64_t(i / 32 % 2) << 63;
}
inline Input input(uint64_t i) {
  Input in;
  uint64_t r[8];
  for (int k = 0; k < 8; ++k) r[k] = mixed(8 * i + k + 1);
  for (int k = 0; k < 4; ++k) in.s[k] = uint32_t(r[k]);
  for (int k = 0; k < 3; ++k) in.d[k] = r[k + 4];
  in.p = r[7];
  if (i < 4096) {  // all pairs of edges
    in.s[0] = edge32(uint32_t(i)), in.s[1] = edge32(uint32_t(i >> 6)), in.s[2] = edge32(uint32_t(i * 7 + (i >> 5)));
    in.d[0] = edge64(uint32_t(i)), in.d[1] = edge64(uint32_t(i >> 6)), in.d[2] = edge64(uint32_t(i * 7 + (i >> 5)));
    in.p = (r[7] >> (i % 64)) + (i % 3 - 1), in.s[3] = uint32_t(in.p);
  } else if (i % 4 == 1) {  // exponents beside each other, so that sums cancel
    for (int k = 1; k < 3; ++k) in.s[k] = (in.s[k] & 0x807FFFFF) | ((((in.s[0] >> 23 & 255) + uint32_t(r[k] >> 32) % 5) & 255) << 23);
    for (int k = 1; k < 3; ++k) in.d[k] = (in.d[k] & 0x800FFFFFFFFFFFFF) | ((((in.d[0] >> 52 & 2047) + uint64_t(r[k] >> 40) % 5) & 2047) << 52);
  } else if (i % 4 == 2) {  // the size of integers, some with few bits
    in.s[0] = (in.s[0] & 0x807FFFFF & ~(r[1] >> 40 & 0x7FFFFF)) | uint32_t(124 + (r[0] >> 32) % 70) << 23;
    in.d[0] = (in.d[0] & 0x800FFFFFFFFFFFFF & ~(r[1] & r[2] & 0xFFFFFFFFFFFFF)) | (1020 + (r[0] >> 40) % 70) << 52;
    in.p >>= r[3] >> 32 & 63, in.p &= ~(r[1] >> 32), in.s[1] = in.s[0] ^ uint32_t(r[2] >> 62), in.s[2] = in.s[2] >> 1;
  } else if (i % 4 == 3) {  // x * y + z with z beside the product
    const float x = 1.0f + float(in.s[0] >> 9) * 0x1p-23f, y = 1.0f + float(in.s[1] >> 9) * 0x1p-23f, z = -x * y;
    const double u = 1.0 + double(in.d[0] >> 12) * 0x1p-52, v = 1.0 + double(in.d[1] >> 12) * 0x1p-52, w = -u * v;
    __builtin_memcpy(&in.s[0], &x, 4), __builtin_memcpy(&in.s[1], &y, 4), __builtin_memcpy(&in.s[2], &z, 4);
    __builtin_memcpy(&in.d[0], &u, 8), __builtin_memcpy(&in.d[1], &v, 8), __builtin_memcpy(&in.d[2], &w, 8);
    in.s[2] += uint32_t(r[2] >> 62), in.d[2] += r[3] >> 62;
  }
  if (i >= 16384 && i % 64 == 5) {  // behind the inputs of golden.txt: NaNs of any kind, often two or three beside each other
    for (int k = 0; k < 3; ++k)
      if (r[3] >> (32 + 2 * k) & 3) in.s[k] |= 0x7F800001, in.d[k] |= 0x7FF0000000000001;
  }
  return in;
}

// The FP64 word for the functions of bits: that of the input, and for one in eight a NaN of any kind, of which the 16,384 inputs of golden.txt have few.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t word64(uint64_t d, uint64_t p) { return p % 8 ? d : d | 0x7FF0000000000001; }

#define DIRECTED(m)                                                                                                                                      \
  S(__fadd_##m, (x, y)) S(__fsub_##m, (x, y)) S(__fmul_##m, (x, y)) S(__fdiv_##m, (x, y)) S(__fmaf_##m, (x, y, z)) S(__fsqrt_##m, (x)) D(__dadd_##m, (u, v)) \
  D(__dsub_##m, (u, v)) D(__dmul_##m, (u, v)) D(__ddiv_##m, (u, v)) I(__float2int_##m, (x))
#define ALL(m)                                                                                                                                            \
  S(__frcp_##m, (x)) S(__fmaf_ieee_##m, (x, y, z)) D(__dsqrt_##m, (u)) D(__drcp_##m, (u)) D(__fma_##m, (u, v, w)) I(__float2uint_##m, (x))               \
  L(__float2ll_##m, (x)) L(__float2ull_##m, (x)) I(__double2int_##m, (u)) I(__double2uint_##m, (u)) L(__double2ll_##m, (u)) L(__double2ull_##m, (u))      \
  S(__double2float_##m, (u)) S(__int2float_##m, (int(p))) S(__uint2float_##m, (uint32_t(p))) S(__ll2float_##m, ((long long)p))                            \
  S(__ull2float_##m, ((unsigned long long)p)) D(__ll2double_##m, ((long long)p)) D(__ull2double_##m, ((unsigned long long)p))
// To nearest, and the integer functions beside them: in other headers of emu/
#define HALF_OF_FLOAT_RN(x) __half_as_ushort(__float2half_rn(x))
#define FLOAT_OF_HALF(h) __half2float(__ushort_as_half(h))
#define NEAREST                                                                                                                                              \
  S(__fadd_rn, (x, y)) S(__fsub_rn, (x, y)) S(__fmul_rn, (x, y)) S(__fdiv_rn, (x, y)) S(__fmaf_rn, (x, y, z)) S(__fsqrt_rn, (x)) D(__dadd_rn, (u, v))       \
  D(__dsub_rn, (u, v)) D(__dmul_rn, (u, v)) D(__ddiv_rn, (u, v)) I(HALF_OF_FLOAT_RN, (x)) S(FLOAT_OF_HALF, ((unsigned short)p)) I(__popc, (uint32_t(p)))    \
  I(__clz, (uint32_t(p))) I(__byte_perm, (uint32_t(p), in_s3, uint32_t(p >> 32))) I(__float2int_rn, (x))
// The bits of a number, NaNs and all, and the one that ends at 0 and 1
#define BITS                                                                                                                                                 \
  S(__int_as_float, (int(in_s0))) S(__uint_as_float, (in_s0)) I(__float_as_int, (x)) I(__float_as_uint, (x)) S(__saturatef, (x))                            \
  D(__longlong_as_double, ((long long)in_d0)) L(__double_as_longlong, (q)) I(__double2hiint, (q)) I(__double2loint, (q)) D(__hiloint2double, (int(in_s3), int(in_s0)))
#define CALLS DIRECTED(rz) DIRECTED(ru) DIRECTED(rd) ALL(rn) ALL(rz) ALL(ru) ALL(rd) D(__int2double_rn, (int(p))) D(__uint2double_rn, (uint32_t(p))) S(__frsqrt_rn, (x)) NEAREST BITS

#define S(f, a) k##f,
#define D(f, a) k##f,
#define I(f, a) k##f,
#define L(f, a) k##f,
enum Function { CALLS kFunctions };
#undef S
#undef D
#undef I
#undef L
