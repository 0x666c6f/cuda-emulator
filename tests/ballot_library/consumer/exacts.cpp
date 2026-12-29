// SPDX-License-Identifier: Apache-2.0
#include "exacts.h"

#include "mma_exact.h"
#include "mma_s8.h"

JOINED_EXACT(SIDE) {
  if (op < kExactFp16) {
    const auto product = op == kS8S8 ? emu::mma_s8 : op == kU8S8 ? emu::mma_u8s8 : emu::mma_u4s4;
    product((int*)d, a, b, (const int*)c);
    return;
  }
  float sum[4];
  if (c) memcpy(sum, c, 16);
  if (op == kExactFp16) emu::mma_exact::fp16(c ? sum : nullptr, a, b);
  if (op == kExactBf16) emu::mma_exact::mma_bf16(c ? sum : nullptr, a, b ? b[0] : 0, b ? b[1] : 0);
  if (op == kExactBf16Acc) emu::mma_exact::mma_bf16_acc(c ? sum : nullptr, a, b ? b[0] : 0, b ? b[1] : 0);
  memcpy(d, sum, 16);
}
