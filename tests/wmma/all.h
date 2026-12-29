// SPDX-License-Identifier: Apache-2.0
// The inputs, and all launches in order. The including file has LAUNCH((kernel), blocks, threads, (arguments)), memory(bytes) and result(name, words, bytes).
#ifndef WMMA_ALL_H
#define WMMA_ALL_H

#include "../mma_forms/cases.h"
#include "kernels.h"
#include "overloads.h"

constexpr uint32_t kCases = 48;

template <class T> struct Name { static constexpr const char* text = "s32"; };
template <> struct Name<__half> { static constexpr const char* text = "f16"; };
template <> struct Name<__nv_bfloat16> { static constexpr const char* text = "bf16"; };
template <> struct Name<precision::tf32> { static constexpr const char* text = "tf32"; };
template <> struct Name<float> { static constexpr const char* text = "f32"; };
template <> struct Name<double> { static constexpr const char* text = "f64"; };
template <> struct Name<signed char> { static constexpr const char* text = "s8"; };
template <> struct Name<unsigned char> { static constexpr const char* text = "u8"; };
template <> struct Name<experimental::precision::u4> { static constexpr const char* text = "u4"; };
template <> struct Name<experimental::precision::s4> { static constexpr const char* text = "s4"; };
template <> struct Name<experimental::precision::b1> { static constexpr const char* text = "b1"; };

inline void put(unsigned char* memory, size_t index, int bits, uint64_t v) {
  if (bits >= 8) memcpy(memory + index * size_t(bits / 8), &v, size_t(bits / 8));
  else {
    unsigned char& x = memory[index * size_t(bits) / 8];
    const int by = int(index * size_t(bits) % 8), mask = ((1 << bits) - 1) << by;
    x = (unsigned char)((x & ~mask) | int(v) << by);
  }
}
inline uint32_t stride(int line, int bits, uint32_t more) {  // in steps of 16 bytes
  const uint32_t step = uint32_t(128 / bits);
  return (uint32_t(line) + step - 1) / step * step + more * step;
}
// The matrices of a case: those of tests/mma_forms for the instruction of 16 x 8, twice for a tile of 256 elements, where one factor is common to both halves.
inline void make(int m, int n, int k, const char* type, const char* sum, int bits_d, bool rows_a, bool rows_b, uint32_t number, uint64_t seed, Input& x) {
  char name[96];
  const bool small = m * n == 64;
  snprintf(name, sizeof name, "mma.sync.aligned.m%dn8k%d.row.col.%s.%s.%s.%s%s", small ? 8 : 16, k, sum, type, type, sum, k == 128 ? ".and.popc" : "");
  const emu::mma::Form f = emu::mma::form(name);
  cases::Random r = {seed * 1000003u + number * 7919u + uint32_t(m) * 131u + uint32_t(k) * 17u + uint32_t(type[0]) * 257u + uint32_t(type[1]) + uint32_t(sum[1]) * 65537u};
  const cases::Maker t[2] = {{f, r, number}, {f, r, number}};
  const int wa = f.bits(f.a), wc = f.bits(f.c), common = int(number / 16 % 2);
  for (unsigned char& byte : x.a) byte = (unsigned char)r.next();
  for (unsigned char& byte : x.b) byte = (unsigned char)r.next();
  for (unsigned char& byte : x.c) byte = (unsigned char)r.next();
  x.rows_c = number & 1, x.rows_d = number >> 1 & 1, x.in_place = number >> 2 & 1, x.unused = 0;
  x.lda = stride(rows_a ? k : m, wa, number % 3), x.ldb = stride(rows_b ? n : k, wa, number / 3 % 3), x.ldc = stride(x.rows_c ? n : m, wc, number % 3);
  x.ldd = stride(x.rows_d ? n : m, bits_d, number / 3 % 3);
  const bool flipped = n == 32;  // 8 x 32: the tall factor is B
  const int rows = flipped ? n : m, columns = flipped ? m : n;
  const auto line = [&](int i, int kk) { return t[m == 16 ? common : i / 16].a[i % 16][kk]; };         // of the tall factor
  const auto other = [&](int kk, int j) { return t[columns == 16 ? j / 8 : common].b[kk][j % 8]; };    // of the other
  for (int i = 0; i < rows; i++)
    for (int kk = 0; kk < k; kk++) flipped ? put(x.b, rows_b ? kk * x.ldb + i : i * x.ldb + kk, wa, line(i, kk)) : put(x.a, rows_a ? i * x.lda + kk : kk * x.lda + i, wa, line(i, kk));
  for (int j = 0; j < columns; j++)
    for (int kk = 0; kk < k; kk++) flipped ? put(x.a, rows_a ? j * x.lda + kk : kk * x.lda + j, wa, other(kk, j)) : put(x.b, rows_b ? kk * x.ldb + j : j * x.ldb + kk, wa, other(kk, j));
  for (int i = 0; i < rows; i++)
    for (int j = 0; j < columns; j++) {
      const uint64_t v = t[(small ? 0 : rows == 32 ? i / 16 : j / 8)].c[i % 16][j % 8];
      const int row = flipped ? j : i, column = flipped ? i : j;
      put(x.c, x.rows_c ? row * x.ldc + column : column * x.ldc + row, wc, v);
    }
}

template <class T> constexpr bool is_rows = false;
template <> constexpr bool is_rows<row_major> = true;

inline void run_all(uint64_t seed) {
  Input* in = static_cast<Input*>(memory(kCases * sizeof(Input)));
  Output* out = static_cast<Output*>(memory(kCases * sizeof(Output)));
#define FILL(M, N, K, T, LA, LB, D, C)                                                                                                      \
  for (uint32_t i = 0; i < kCases; i++) make(M, N, K, Name<T>::text, Name<C>::text, 8 * sizeof(D), is_rows<LA>, is_rows<LB>, i, seed, in[i]);           \
  memset(out, 0xA5, kCases * sizeof *out);
#define ONE(M, N, K, T, LA, LB, D, C, E)                                                                                                 \
  FILL(M, N, K, T, LA, LB, D, C)                                                                                                         \
  LAUNCH((product_kernel<M, N, K, T, LA, LB, D, C, E>), kCases, 32, (in, out));                                                          \
  result(#M "x" #N "x" #K " " #T " " #LA " " #LB " " #D " " #C " " #E, out, kCases * sizeof *out);
  OVERLOADS(ONE)
#undef ONE
#define ONE(M, N, K, T, LA, LB, C, E)                                                                                                    \
  FILL(M, N, K, T, LA, LB, C, C)                                                                                                         \
  LAUNCH((shared_kernel<M, N, K, T, LA, LB, C, C, E>), kCases, 64, (in, out));                                                           \
  result("shared " #M "x" #N "x" #K " " #T " " #LA " " #LB " " #C " " #E, out, kCases * sizeof *out);
  ONE(16, 16, 16, __half, row_major, col_major, __half, -1)
  ONE(32, 8, 16, __half, col_major, row_major, float, -1)
  ONE(8, 32, 16, __nv_bfloat16, row_major, row_major, float, -1)
  ONE(8, 32, 16, signed char, col_major, col_major, int, 1)
  ONE(32, 8, 16, unsigned char, row_major, row_major, int, 0)
  ONE(16, 16, 8, precision::tf32, col_major, row_major, float, -1)
  ONE(8, 8, 4, double, row_major, col_major, double, -1)
  ONE(8, 8, 32, experimental::precision::s4, row_major, col_major, int, 1)
  ONE(8, 8, 128, experimental::precision::b1, row_major, col_major, int, 3)
#undef ONE
#undef FILL

  uint32_t* bits = static_cast<uint32_t*>(memory(64));
  const uint32_t values[16] = {0, 1, 0x80000000u, 0x3F800000u, 0xBF9E0651u, 0x7F800000u, 0xFFC12345u, 0x00000FFFu, 7, 8, 15, 16, 0xFFFFFFFFu, 0x3C00BC01u, 0x80u, 0x7Fu};
  memcpy(bits, values, 64);
  uint32_t* words = static_cast<uint32_t*>(memory(1u << 24));
  LAUNCH((fill_kernel), 16, 32, (bits, words));
  result("fill_fragment", words, 16 * 11 * 256 * 4);
  LAUNCH((tf32_kernel), 4096, 256, (0u, words));
  result("__float_to_tf32", words, 1u << 24);

  // 64 x 64 numbers near 1, two warps a block.
  cases::Random r = {seed + 5};
  uint16_t* factors = static_cast<uint16_t*>(memory(2 * 4096 * 2));
  float* product = static_cast<float*>(memory(4096 * 4));
  for (int i = 0; i < 2 * 4096; i++) factors[i] = uint16_t((r.next() & 0x83FF) | uint32_t(r.between(11, 18)) << 10);
  LAUNCH((gemm_kernel<__half>), 8, 64, (reinterpret_cast<const __half*>(factors), reinterpret_cast<const __half*>(factors + 4096), product, 4));
  result("gemm __half", product, 4096 * 4);
  for (int i = 0; i < 2 * 4096; i++) factors[i] = uint16_t((r.next() & 0x807F) | uint32_t(r.between(123, 130)) << 7);
  LAUNCH((gemm_kernel<__nv_bfloat16>), 8, 64, (reinterpret_cast<const __nv_bfloat16*>(factors), reinterpret_cast<const __nv_bfloat16*>(factors + 4096), product, 4));
  result("gemm __nv_bfloat16", product, 4096 * 4);
}

#endif
