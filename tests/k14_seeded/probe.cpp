// SPDX-License-Identifier: Apache-2.0
// One input per handshake. Only the caller has the answers.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))
#include "k14_sample.cu"

static_assert(sizeof(SpkStepCtl) == 512 && offsetof(SpkStepCtl, flags_out) == 332);
static_assert(sizeof(SpkDraftGen) == 28800 && SPK_PICK_ROWS >= 8 && SPK_PICK_PARTS == 64);
static_assert(SPK_SV_SAMPLE == 1 && SPK_SV_VERIFY == 2 && SPK_SV_COUPLED == 4);

static void need(bool ok) {
  if (!ok) emu::stop("K14 seeded invariant");
}

template<class T> static std::vector<T> take(size_t n) {
  std::vector<T> v(n);
  if (n && fread(v.data(), sizeof(T), n, stdin) != n) emu::stop("short seeded input");
  return v;
}

int main() {
  emu::require_build();
  volatile float tiny = __uint_as_float(1);
  need(std::fegetround() == FE_TONEAREST && double(tiny) == 0x1p-149);
  static unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  Pick parts[SPK_PICK_ROWS * SPK_PICK_PARTS];
  SpkRt rt{};
  rt.sm_count = 64;
  rt.pick_parts = parts;
  auto calls = take<uint32_t>(1)[0];
  need(calls && calls <= 1200);
  while (calls--) {
    const auto h = take<uint32_t>(4);
    const auto ops = h[0], rows = h[1], v = h[2], cap = h[3];
    need(rows >= 1 && rows <= 8);
    if (cap) {
      need((ops == 1 || ops == 3 || ops == 5 || ops == 7) && v == 50000);
      need(cap == 8 || cap == 64 || cap == 256 || cap == 512);
    } else {
      need((ops == 1 || ops == 3) && (v == 5 || v == 33 || v == 1000 || v == 4097 || v == 40000 || v == 262144));
    }
    struct { uint64_t lo; SpkStepCtl ctl; uint64_t hi; } guard{91, {}, 92};
    auto& ctl = guard.ctl;
    ctl = take<SpkStepCtl>(1)[0];
    need(ctl.rows == rows && ctl.k_drafts == rows - 1 && !ctl.draft_records && !ctl.n_stop_ids);
    need(ctl.temperature >= 0 && ctl.temperature <= 1 && ctl.min_p >= 0.005f && ctl.min_p <= 1);
    const float t = ctl.temperature;
    const auto logits = take<float>(cap ? 4 : v * rows);
    const auto ids = take<uint32_t>(cap * rows);
    const auto scores = take<float>(cap * rows);
    const auto gens = take<SpkDraftGen>((ops & 4) ? 2 : 0);
    const auto old_logits = logits, old_scores = scores;
    const auto old_ids = ids;
    const auto old_gens = gens;
    const uint64_t ptr = gens.empty() ? 0 : uintptr_t(gens.data());
    ctl.draft_records = ptr;
    // Additional pointwise diagnostic on precisely these inputs, no weight launcher.
    std::vector<double> weights;
    for (unsigned r = 0; r < rows; ++r) {
      const auto n = cap ? ctl.cand_count[r] : v;
      need(n && n <= (cap ? cap : v));
      const float* p = cap ? scores.data() + r * cap : logits.data() + r * v;
      for (unsigned i = 0; i < n; ++i) need(std::isfinite(p[i]));
      if (t > 0) {
        const float m = __fdiv_rn(*std::max_element(p, p+n), t);
        for (unsigned i = 0; i < n; ++i) weights.push_back(exp64(double(rel_logit(p[i], t, m))));
      }
    }
    std::vector<uint32_t> out(rows+2, 0xeeeeeeeeu);
    out.front() = 93;
    out.back() = 94;
    SpkSampleArgs a{};
    a.ctl = &ctl;
    a.logits = logits.data();
    a.sampled = out.data()+1;
    if (cap) { a.cand_ids = ids.data(); a.cand_logits = scores.data(); }
    a.rows = rows;
    a.ops = ops;
    a.vocab = v;
    a.cap = cap;
    a.ring_entries = 9;
    for (auto& p : parts) p = Pick{0, 0xfffffffeu};
    need(spk_k_sample_verify(&rt, &a) == SPK_OK && !rt.err[0]);
    need(guard.lo == 91 && guard.hi == 92 && out.front() == 93 && out.back() == 94);
    need(ctl.draft_records == ptr && ids == old_ids);
    need(!memcmp(logits.data(), old_logits.data(), logits.size()*4));
    need(!cap || !memcmp(scores.data(), old_scores.data(), scores.size()*4));
    need(!ptr || !memcmp(gens.data(), old_gens.data(), 57600));
    ctl.draft_records = 0; // sample.rs:111
    const auto slices = cap ? 0u : std::min((v+4095)/4096, (64+rows-1)/rows);
    for (unsigned i = 0; i < SPK_PICK_ROWS*64; ++i)
      need((parts[i].id != 0xfffffffeu) == (i/64 < rows && i%64 < slices));
    need(fwrite(out.data()+1, 4, rows, stdout) == rows && fwrite(&ctl, 512, 1, stdout) == 1);
    need(weights.empty() || fwrite(weights.data(), 8, weights.size(), stdout) == weights.size());
    need(!fflush(stdout));
  }
  need(getchar() == EOF && !ferror(stdin));
}
