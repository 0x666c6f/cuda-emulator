// CPU only. Include the same translation unit as the sampler, without rewriting it.
#include <cstdio>
#include <cstring>
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))
#include "k14_sample.cu"

static_assert((-3 >> 1) == -2 && SPK_SV_KEEP_MAX == 2048);
static void check(bool ok) {
  if (!ok) emu::stop("K14 truncation fixture invariant");
}

int main() {
  emu::require_build();
  static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
  SpkRt rt{};
  rt.sm_count = 1;
  unsigned cases;
  check(scanf("%u", &cases) == 1 && cases && cases <= 512);
  while (cases--) {
    unsigned route, n, k, p;
    unsigned long long seed, pos;
    check(scanf("%u%u%u%x%llu%llu", &route, &n, &k, &p, &seed, &pos) == 6);
    check(route <= 2 && n && n <= 64 && pos);
    Draw d{};
    d.seed = seed;
    d.top_k = k;
    d.top_p = __uint_as_float(p);
    check(d.top_p > 0 && d.top_p <= 1);
    uint32_t ids[64];
    double weights[64];
    float logits[64];
    for (unsigned i = 0; i < n; ++i) {
      unsigned long long bits;
      check(scanf("%u%llx", &ids[i], &bits) == 2);
      if (route) logits[i] = __uint_as_float(unsigned(bits));
      else weights[i] = emu::bits<double>(bits);
    }
    if (!route) {
      double z;
      const auto count = truncate_row(weights, n, d, &z);
      check(count && count <= n);
      const auto id = draw_row(ids, weights, count, z, d, pos);
      printf("%u %016llx %u\n", count, emu::bits<unsigned long long>(z), id);
      continue;
    }

    // Both implementations of the ranked walk. No VERIFY or sampled draft.
    SpkStepCtl ctl{};
    ctl.request_seed = seed;
    ctl.position = pos - 1;
    ctl.rows = 1;
    ctl.cand_count[0] = n;
    ctl.temperature = 0.75f;
    ctl.min_p = 0.125f;
    ctl.top_k = k;
    ctl.top_p = d.top_p;
    unsigned char before[sizeof ctl];
    memcpy(before, &ctl, sizeof ctl);
    uint32_t out[] = {71, 0xffffffffu, 73};
    SpkSampleArgs a{};
    a.ops = SPK_SV_SAMPLE | (route == 2 ? SPK_SV_COUPLED : 0);
    a.ctl = &ctl;
    a.rows = 1;
    a.cap = n;
    a.cand_ids = ids;
    a.cand_logits = logits;
    a.sampled = out + 1;
    check(spk_k_sample_verify(&rt, &a) == SPK_OK && !rt.err[0]);
    check(!memcmp(&ctl, before, sizeof ctl) && out[0] == 71 && out[2] == 73);
    printf("%u\n", out[1]);
  }
}
