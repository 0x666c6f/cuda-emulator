// SPDX-License-Identifier: Apache-2.0
// The ballot of API 1, in the same program as the one with an int.
#include <type_traits>

#include "ballot.h"

#ifndef BALLOT_FAULT  // verify.py: a faulty header has another type
static_assert(std::is_same<decltype(&__ballot_sync), uint32_t (*)(uint32_t, bool)>::value, "API 1");
#endif

uint32_t default_ballot_of(uint32_t witness, bool says_yes) { return ballot_of(witness, says_yes); }
uint32_t default_ballot_over(uint32_t mask, uint32_t (&evaluated)[2]) { return ballot_over(mask, evaluated); }
