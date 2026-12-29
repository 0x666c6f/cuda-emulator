// SPDX-License-Identifier: Apache-2.0
#define CUDA_EMU_ENABLE_BALLOT_INT
#define CUDA_EMU_ENABLE_ANY_SYNC
#include "ballots.h"
#include "cuda_builtins.h"

uint32_t NAME(SIDE, _int)(float predicate) { return __ballot_sync(0xFFFFFFFF, predicate); }
int NAME(SIDE, _any)(int predicate) { return __any_sync(0xFFFFFFFF, predicate); }
