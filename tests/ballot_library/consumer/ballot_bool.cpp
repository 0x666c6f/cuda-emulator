// SPDX-License-Identifier: Apache-2.0
#include "ballots.h"
#include "cuda_builtins.h"

uint32_t NAME(SIDE, _bool)(float predicate) { return __ballot_sync(0xFFFFFFFF, predicate); }
