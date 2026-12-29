// SPDX-License-Identifier: Apache-2.0
// The votes and the shuffles in the program and in its shared library: operations.cpp is built once for each, with another SIDE.
#pragma once
#include <stdint.h>

enum Op { kAny, kAll, kXor, kUp, kIndex, kDown, kShared, kBallot = kShared, kOps };  // the ballot is only for a warp at two instructions
enum Type { kInt, kUnsigned, kFloat, kTypes };                                        // of a shuffle's value
#define OPERATION(side) __attribute__((visibility("default"))) uint32_t side##_operation(Op op, Type type, uint32_t mask, uint32_t word, uint32_t by)
OPERATION(program);
OPERATION(library);
#define JOINED(side) OPERATION(side)
