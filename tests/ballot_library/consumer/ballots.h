// SPDX-License-Identifier: Apache-2.0
// The same votes in the program and in its shared library: ballot_int.cpp and ballot_bool.cpp are built once for each, with another SIDE.
#pragma once
#include <stdint.h>

#define SHOWN __attribute__((visibility("default")))
#define VOTES(side) \
  SHOWN uint32_t side##_int(float predicate), side##_bool(float predicate); \
  SHOWN int side##_any(int predicate);
VOTES(program)
VOTES(library)
#define JOIN(side, name) side##name
#define NAME(side, name) JOIN(side, name)
