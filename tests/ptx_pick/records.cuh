// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
using B = uint8_t;
using H = uint16_t;
using U = uint32_t;
using L = uint64_t;

struct Input {
  L x, y;
  U z, guard;
};
static_assert(sizeof(Input) == 24);
constexpr U panel = 65536, total = 4 * panel, block = 64;
#include "lanes.h"
#include "choices.h"
#include "predicates.h"
