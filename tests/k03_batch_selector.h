/* k03_batch_selector.h: Compiles Sparkplug's production `k03_batch.cu` selector (`spk_linear_batch_takes`)
 * and provides an ODR-safe fail-closed `spk_linear_batch` (`SPK_E_UNSUPPORTED`) stub for CPU functional tests.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Paired ODR-safe consumer usage:
 *   1. Standalone multi-TU builds compile one translation unit that includes `k03_batch_selector.h`; it exports
 *      both `spk_linear_batch_takes` and a weak `spk_linear_batch` refusal stub (`SPK_E_UNSUPPORTED`).
 *   2. When paired with Sparkplug's `hosttest/emu/k03_emu.cpp`, remove only `k03_emu.cpp`'s 1-line false predicate
 *      (`bool spk_linear_batch_takes(const SpkLinearArgs*) { return false; }`); `k03_emu.cpp`'s strong
 *      `spk_linear_batch` definition overrides the weak symbol below without duplicate-symbol ODR conflict, or
 *      define `SPARKPLUG_K03_OMIT_BATCH_STUB` to omit the weak stub explicitly.
 */
#ifndef SPARKPLUG_TESTS_K03_BATCH_SELECTOR_H
#define SPARKPLUG_TESTS_K03_BATCH_SELECTOR_H

#ifndef SPK_L2HINT_K03
#define SPK_L2HINT_K03 0
#endif

#include <cuda_emu.h> /* adapters/sparkplug/cuda_emu.h */

#include "api.h"

static inline float __int_as_float(int32_t v) { return emu::bits<float>(v); }

namespace {
[[maybe_unused]] alignas(128) thread_local unsigned long long smem8[(128u << 10) / 8u];
}  // namespace

#ifndef K03_BATCH_CU_SOURCE
#define K03_BATCH_CU_SOURCE "k03_batch.cu"
#endif

#define spk_launch_alone emu::launch
#define spk_linear_batch k03_emu_batch_unmodelled_body
#include K03_BATCH_CU_SOURCE
#undef spk_linear_batch
#undef spk_launch_alone

#define SPARKPLUG_K03_EMU_BATCH_SELECTOR_PROVIDED 1

#ifndef SPARKPLUG_K03_OMIT_BATCH_STUB
__attribute__((weak)) SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs*, bool) {
  return spk_fail(rt, SPK_E_UNSUPPORTED, "the batch kernels are not here");
}
#endif

#endif /* SPARKPLUG_TESTS_K03_BATCH_SELECTOR_H */
