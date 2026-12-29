// SPDX-License-Identifier: Apache-2.0
// The two matrix products with K = 16 in the program and in its shared library: products.cpp is built once for each, with another SIDE.
#pragma once
#include <stdint.h>

#define PRODUCTS(side)                                                                                                     \
  __attribute__((visibility("default"))) void side##_fp16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]); \
  __attribute__((visibility("default"))) void side##_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
PRODUCTS(program);
PRODUCTS(library);
#define JOIN(side, name) side##name
#define NAME(side, name) JOIN(side, name)
