// Opt-in probe: CUDA_EMU_ENABLE_CLZ exposes uint32_t __clz(uint32_t) for standalone device TUs.
#define CUDA_EMU_ENABLE_CLZ
#include "probes.h"

#include "api.h"
#include "cuda_builtins.h"

#if defined(__clz) || defined(clz)
#error "opt-in __clz must be a typed inline function, not a macro"
#endif

static_assert(__clz(0u) == 32u, "opt-in constexpr __clz(0)");
static_assert(__clz(0x80000000u) == 0u, "opt-in constexpr __clz(high bit)");
static_assert(__clz(1u) == 31u, "opt-in constexpr __clz(bit 0)");

namespace clz_core_test {

bool run_optin_probe(const uint32_t* masks, size_t n, uint64_t vis0_base, uint64_t* out_checksum) {
  emu::require_build();
  uint64_t acc = 0x9E3779B97F4A7C15ull;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t live = masks[i];
    const uint32_t optin_c = __clz(live);
    const uint32_t core_c = emu::clz(live);
    if (optin_c != core_c) return false;

    const uint64_t vis0 = vis0_base + (uint64_t)i * 13ull;
    uint64_t optin_vmax = 0ull;
    for (int once = 0; once < 1; ++once) {
      if (live == 0u) continue;
      const uint64_t vmax = vis0 + (31u - __clz(live));
      optin_vmax = vmax;
    }
    const uint64_t core_vmax = live == 0u ? 0ull : vis0 + (uint64_t)(31u - emu::clz(live));
    if (optin_vmax != core_vmax) return false;
    acc ^= (optin_vmax + ((uint64_t)optin_c << 40) + (uint64_t)i) * 0xBF58476D1CE4E5B9ull;
  }
  *out_checksum = acc;
  return true;
}

}  // namespace clz_core_test
