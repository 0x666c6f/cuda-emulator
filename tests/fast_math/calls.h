// SPDX-License-Identifier: Apache-2.0
// The fast FP32 functions, called once each, and their inputs. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif

// X(name, value) with x and y the operands, and s and c two floats to write to
#define FUNCTIONS(X)                                                                                                    \
  X(__sinf, __sinf(x)) X(__cosf, __cosf(x)) X(__tanf, __tanf(x)) X(__sincosf_sin, (__sincosf(x, &s, &c), s))            \
  X(__sincosf_cos, (__sincosf(x, &s, &c), c)) X(__expf, __expf(x)) X(__exp10f, __exp10f(x)) X(__logf, __logf(x))        \
  X(__log2f, __log2f(x)) X(__log10f, __log10f(x)) X(__tanhf, __tanhf(x)) X(__powf, __powf(x, y))

struct Words {
  uint32_t x, y;
};
constexpr uint32_t kSample = 1u << 20;
// Every word for a function of one number. For __powf every pair of upper halves, each half written twice.
BOTH inline Words every(uint32_t i, bool two) { return two ? Words{(i >> 16) * 0x10001u, (i & 0xFFFFu) * 0x10001u} : Words{i, 0}; }
// First the 9 words around each power of two of both signs, or 64 edges against each other. Then words all over the range; for __powf half of them near 1 with y up to 128.
BOTH inline Words sample(uint32_t i, bool two) {
  if (!two) return {i < 4608u ? (i / 9u << 23) + i % 9u - 4u : i * 4097u, 0};
  const uint32_t edge[] = {0, 1, 0x007FFFFF, 0x00800000, 0x00800001, 0x33800000, 0x3EAAAAAB, 0x3F000000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x3FC00000, 0x40000000, 0x40400000, 0x40490FDB, 0x40800000,
                           0x41200000, 0x42FC0000, 0x42FE0000, 0x43000000, 0x43150000, 0x43160000, 0x4B7FFFFF, 0x4B800000, 0x4B800001, 0x501502F9, 0x7F000000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF};
  if (i < 4096u) return {edge[i % 32u] | (i >> 5 & 1u) << 31, edge[i >> 6 & 31u] | (i >> 11) << 31};
  const uint32_t a = i * 0x9E3779B1u, b = (a ^ a >> 15) * 0x85EBCA77u, d = b ^ b >> 13;
  return i & 1u ? Words{a ^ a >> 16, d} : Words{0x3F000000u + (a >> 7), (d & 0x807FFFFFu) + 0x3F000000u + ((d >> 23 & 7u) << 23)};
}
