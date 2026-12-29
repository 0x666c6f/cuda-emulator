// SPDX-License-Identifier: Apache-2.0
// The integer products and the exact ones in the program and in its shared library: exacts.cpp is built once for each, with another SIDE.
#pragma once
#include <stdint.h>

enum Exact { kS8S8, kU8S8, kU4S4, kExactFp16, kExactBf16, kExactBf16Acc, kExacts };
// The words of C and D are of int or float, as the product has them.
#define EXACT(side) __attribute__((visibility("default"))) void side##_exact(Exact op, uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c)
EXACT(program);
EXACT(library);
#define JOINED_EXACT(side) EXACT(side)
