// Coexistence probe: default cuda_builtins.h in one translation unit with a __clz of the caller's own.
#include "probes.h"

#include "api.h"
#include "cuda_builtins.h"

#if defined(__clz) || defined(clz) || defined(CUDA_EMU_ENABLE_CLZ)
#error "default cuda_builtins.h must not define __clz/clz macros or opt-in global __clz"
#endif

static inline uint32_t __clz(uint32_t v) { return v ? (uint32_t)__builtin_clz(v) : 32u; }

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
      if (live == 0u) continue;
      const uint64_t vmax = vis0 + (31u - __clz(live));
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
