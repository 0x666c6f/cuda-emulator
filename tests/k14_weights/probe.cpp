// CPU probe of the two launchers. The switches come from check.py.
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <vector>
#include "cuda_emu.h"  // Sparkplug adapter
#include "api.h"
#ifndef OMIT_FSUB
#include "fsub_rn.h"
#endif
#ifndef OMIT_ATTRIBUTE
#define __noinline__ __attribute__((noinline))
#endif
#include "k14_sample.cu"

#ifdef __FAST_MATH__
#error K14 needs individual IEEE operations
#endif
static_assert((-3 >> 1) == -2 && SPK_SV_KEEP_MAX == 2048);
static_assert(SPK_CTL_SCREEN_OVERFLOW == 1 && SPK_CTL_NUMERIC_FAULT == 4);

static void require(bool ok) {
  if (!ok) emu::stop("K14 probe invariant failed");
}

static void weights(SpkRt* rt) {
  unsigned n, t, best;
  require(scanf("%u%x%x", &n, &t, &best) == 3 && n && n <= 4096);
  std::vector<float> logits(n);
  for (auto& f : logits) {
    unsigned word;
    require(scanf("%x", &word) == 1);
    f = __uint_as_float(word);
  }
  std::vector<double> out(n + 2, -1.0);
  const auto saved = logits;
  require(spk_m2_sample_weights(rt, logits.data(), out.data() + 1, n, __uint_as_float(t), __uint_as_float(best)) == SPK_OK);
  require(out.front() == -1 && out.back() == -1 && !memcmp(logits.data(), saved.data(), n * sizeof(float)));
  for (unsigned i = 1; i <= n; ++i) printf("%016llx\n", emu::bits<unsigned long long>(out[i]));
}

// Full logits at the capacity boundary, or two screened rows behind a single draft.
// Equal weights give a known uniform target on sorted token IDs 2, 5, 9.
static void draw(SpkRt* rt) {
  unsigned kind;
  unsigned long long seed, pos;
  require(scanf("%u%llu%llu", &kind, &seed, &pos) == 3 && kind <= 6);
  const bool full = kind < 2;
  const uint32_t ids[] = {9, 2, 5, 9, 2, 5};
  std::vector<float> logits(full ? 2048 + kind : 6, 0.0f);
  SpkStepCtl ctl{};
  ctl.rows = full ? 1 : 2;
  ctl.request_seed = seed;
  ctl.position = pos;
  ctl.temperature = ctl.top_p = 1.0f;
  ctl.min_p = kind == 2 ? 0.001f : 0.005f;
  ctl.flags_out = SPK_CTL_SCREEN_OVERFLOW;
  ctl.cand_count[0] = ctl.cand_count[1] = 3;
  SpkDraftGen gen[2]{};
  const bool coupled = kind >= 4;
  if (coupled) {
    ctl.k_drafts = 1;
    ctl.draft_temperature = 1;
    ctl.draft_records = uintptr_t(gen);
    gen[0].position = pos;
    auto& rec = gen[0].drafts[0];
    rec.token = ctl.window_ids[1] = rec.ids[0] = 2;
    rec.n = 1;
    rec.weights[0] = kind == 4 ? 0.0f : 1.0f;
    if (kind == 6) rec.weights[0] = INFINITY;  // finite-only add must refuse
  }
  uint32_t out[] = {31, 31, 31, 31};
  SpkSampleArgs a{};
  a.ctl = &ctl;
  a.rows = ctl.rows;
  a.sampled = out + 1;
  a.ops = SPK_SV_SAMPLE | (coupled ? SPK_SV_COUPLED : 0);
  if (full) {
    a.logits = logits.data();
    a.vocab = logits.size();
  } else {
    a.cand_logits = logits.data();
    a.cand_ids = ids;
    a.cap = 3;
  }
  unsigned char saved[sizeof ctl];
  memcpy(saved, &ctl, sizeof ctl);
  require(spk_k_sample_verify(rt, &a) == SPK_OK);
  const auto flags = ctl.flags_out;
  ctl.flags_out = SPK_CTL_SCREEN_OVERFLOW;
  require(!memcmp(saved, &ctl, sizeof ctl) && out[0] == 31 && out[3] == 31 && (!full || out[2] == 31));
  printf("%u %u %u\n", out[1], out[2], flags);
}

int main(int argc, char** argv) {
  emu::require_build();
  require(argc == 2 && std::fegetround() == FE_TONEAREST);
  volatile float tiny = __uint_as_float(1);
  require(double(tiny) == 0x1p-149);
  static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
  SpkRt rt{};
  Pick parts[SPK_PICK_ROWS * SPK_PICK_PARTS]{};
  rt.sm_count = 1;
  rt.pick_parts = parts;
  if (!strcmp(argv[1], "ptx")) cp_async4z(nullptr, nullptr, 0);
  if (!strcmp(argv[1], "invalid")) {
    float x = 0;
    double y = -1;
    require(spk_m2_sample_weights(&rt, &x, &y, 1, 0, 0) == SPK_E_INVALID && y == -1);
    puts(rt.err);
    return 0;
  }
  unsigned count;
  require(scanf("%u", &count) == 1 && count && count <= 64);
  for (unsigned i = 0; i < count; ++i) {
    if (!strcmp(argv[1], "weights")) weights(&rt);
    else if (!strcmp(argv[1], "draw")) draw(&rt);
    else if (!strcmp(argv[1], "exp")) {
      unsigned long long bits;
      require(scanf("%llx", &bits) == 1);
      printf("%016llx\n", emu::bits<unsigned long long>(exp64(emu::bits<double>(bits))));
    } else return 2;
  }
}
