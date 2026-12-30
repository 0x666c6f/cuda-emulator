// SPDX-License-Identifier: Apache-2.0
// min_max    the answers of the emulator to all pairs of each form of forms.h, 8 bytes each: see README.md
#ifdef COMMON
#include "device_common.h"
#elif defined(BEHIND)
#include "cuda_emu.h"
#endif
#include <cstdio>
#include <type_traits>
#include "device_math.h"
#include "forms.h"

#define X(name, R, A, B, f) static_assert(std::is_same_v<decltype(f(A(), B())), R>, #name);
FORMS(X)
#undef X

int main() {
  static uint64_t out[kOperands * kOperands];
#define X(name, R, A, B, f)                                                                                                             \
  for (int i = 0; i < kOperands * kOperands; ++i) out[i] = word_of(f(Operand<A>::at(i / kOperands), Operand<B>::at(i % kOperands)));    \
  std::fwrite(out, 1, sizeof out, stdout);
  FORMS(X)
#undef X
}
