// SPDX-License-Identifier: Apache-2.0
// One source for two files: check.cpp has the switch, default.cpp has not. All that calls the ballot here is local to its file. A template or an inline
// function that both files share would be two definitions of one name.
#pragma once
#include <limits.h>

#include "cuda_builtins.h"

namespace {
constexpr uint32_t kAll = 0xFFFFFFFF, kWitnesses = 15, kHalf = 0, kMore = 7;
// Volatile, so that the compiler does not see the number that a conversion changes. Every float is in the range of an int: outside it the conversion has no
// defined result.
const volatile float a_half = 0.5f, minus = -0.75f, minus_zero = -0.0f, more = 1.5f, minus_one = -1.0f, largest = 2147483520.0f;
const volatile double below = 0x1.fffffffffffffp-1;
const volatile long long high = 1LL << 32, higher = (1LL << 32) + 2;
const volatile int zero = 0, lowest = INT_MIN, byte = 256;
const volatile unsigned top = 0x80000000u;
const volatile bool no = false, yes = true;

// As in a kernel: one call for the warp, and each lane says yes or no with a value of this type.
template <class V>
uint32_t ballot_if(bool says_yes, V value) {
  return __ballot_sync(kAll, says_yes ? value : V(0));
}
uint32_t ballot_of(uint32_t witness, bool says_yes) {
  switch (witness) {
    case 0: return ballot_if(says_yes, a_half);
    case 1: return ballot_if(says_yes, minus);
    case 2: return ballot_if(says_yes, below);
    case 3: return ballot_if(says_yes, high);
    case 4: return ballot_if(says_yes, zero);
    case 5: return ballot_if(says_yes, minus_zero);
    case 6: return ballot_if(says_yes, no);
    case 7: return ballot_if(says_yes, more);
    case 8: return ballot_if(says_yes, minus_one);
    case 9: return ballot_if(says_yes, largest);
    case 10: return ballot_if(says_yes, higher);
    case 11: return ballot_if(says_yes, lowest);
    case 12: return ballot_if(says_yes, byte);
    case 13: return ballot_if(says_yes, top);
    default: return ballot_if(says_yes, yes);
  }
}
uint32_t ballot_over(uint32_t mask, uint32_t (&evaluated)[2]) { return __ballot_sync((++evaluated[0], mask), (++evaluated[1], true)); }
}  // namespace

// The same two of default.cpp.
uint32_t default_ballot_of(uint32_t witness, bool says_yes);
uint32_t default_ballot_over(uint32_t mask, uint32_t (&evaluated)[2]);
