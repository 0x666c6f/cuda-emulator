// SPDX-License-Identifier: Apache-2.0
// The ballot of API 1, in a file of its own.
#include "cuda_builtins.h"

uint32_t default_ballot(uint32_t mask, int predicate, uint32_t& evaluated) { return __ballot_sync(mask, (++evaluated, predicate != 0)); }
