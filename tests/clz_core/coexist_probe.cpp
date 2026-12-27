// Coexistence probe: default cuda_builtins.h compiled in the same TU as k11_emu.cpp:23.
#include "probes.h"

#include "api.h"
#include "cuda_builtins.h"

#if defined(__clz) || defined(clz) || defined(SPARKPLUG_EMU_ENABLE_CLZ)
#error "default cuda_builtins.h must not define __clz/clz macros or opt-in global __clz"
#endif

// Verbatim line 23 extracted read-only from pinned k11_emu.cpp at 6221cc9f16ab75aa72327659076576cb4212065e.
#include "k11_emu_line23.inc"

namespace clz_core_test {

bool run_coexist_probe(const uint32_t* masks, size_t n, uint64_t vis0_base, uint64_t* out_checksum) {
  emu::require_build();
  uint64_t acc = 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t live = masks[i];
    const uint32_t local_c = __clz(live);
    const uint32_t core_c = emu::clz(live);
    if (local_c != core_c) return false;

    const uint64_t vis0 = vis0_base + (uint64_t)i * 13ull;
    uint64_t local_vmax = 0ull;
    for (int once = 0; once < 1; ++once) {
#include "k11_vmax_step.inc"
      local_vmax = vmax;
    }
    const uint64_t core_vmax = live == 0u ? 0ull : vis0 + (uint64_t)(31u - emu::clz(live));
    if (local_vmax != core_vmax) return false;
    acc ^= (local_vmax + ((uint64_t)core_c << 40) + (uint64_t)i) * 0xBF58476D1CE4E5B9ull;
  }
  *out_checksum = acc;
  return true;
}

}  // namespace clz_core_test
