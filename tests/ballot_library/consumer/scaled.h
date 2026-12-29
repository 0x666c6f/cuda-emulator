// SPDX-License-Identifier: Apache-2.0
// The two products with block scales in the program and in its shared library, with every legal selector: scaled.cpp is built once for each, with another SIDE.
#pragma once
#include <stdint.h>

constexpr uint32_t kE4M3 = 4 * 2 * 4 * 4, kMxfp4 = 2 * 2 * 2 * 4;
// A selector by its number. THREAD_B counts first, then BYTE_B, THREAD_A and BYTE_A.
struct Selector {
  uint32_t byte_a, thread_a, byte_b, thread_b;
};
constexpr Selector e4m3_selector(uint32_t i) { return {i / 32, i / 16 % 2, i / 4 % 4, i % 4}; }
constexpr Selector mxfp4_selector(uint32_t i) { return {i / 16 * 2, i / 8 % 2, i / 4 % 2 * 2, i % 4}; }
struct Fragments {
  float c[4];
  uint32_t a[4], b[2], scale_a, scale_b;
};
#define SCALED(side)                                                                                                         \
  __attribute__((visibility("default"))) void side##_e4m3(uint32_t selector, Fragments& f), side##_mxfp4(uint32_t selector, Fragments& f); \
  __attribute__((visibility("default"))) int* side##_rounding()
SCALED(program);
SCALED(library);
#define JOIN(side, name) side##name
#define NAME(side, name) JOIN(side, name)
