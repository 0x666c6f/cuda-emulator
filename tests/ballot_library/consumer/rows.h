// SPDX-License-Identifier: Apache-2.0
// The row load of the program and of its shared library, and a store in each: rows.cpp is built once for each, with another SIDE.
#pragma once
#include <stdint.h>

#define ROWS(side)                                                                                    \
  __attribute__((visibility("default"))) void side##_rows(uint32_t (&r)[4], const volatile uint32_t* row); \
  __attribute__((visibility("default"))) void side##_store(volatile uint32_t* to, uint32_t value)
ROWS(program);
ROWS(library);
#define JOIN(side, name) side##name
#define NAME(side, name) JOIN(side, name)
