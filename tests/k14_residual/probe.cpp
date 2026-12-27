// Launch the unchanged K14 translation unit on wire images made by residual.py.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))
#include "k14_sample.cu"

static_assert(sizeof(SpkStepCtl) == 512 && offsetof(SpkStepCtl, draft_records) == 240);
static_assert(SPK_SV_SAMPLE == 1 && SPK_SV_VERIFY == 2 && SPK_SV_COUPLED == 4);
static_assert(sizeof(SpkDraftGen) == 28800 && SPK_DRAFT_KEEP == 512 && SPK_SV_KEEP_MAX == 2048);

static void need(bool ok) {
  if (!ok) emu::stop("K14 residual fixture invariant");
}

template <class T>
static std::vector<T> take(size_t n) {
  std::vector<T> v(n);
  need(fread(v.data(), sizeof(T), n, stdin) == n);
  return v;
}

int main() {
  emu::require_build();
  static unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  Pick parts[SPK_PICK_ROWS * SPK_PICK_PARTS]{};
  SpkRt rt{};
  rt.sm_count = 2;
  rt.pick_parts = parts;
  const uint32_t count = take<uint32_t>(1)[0];
  need(count && count <= 512);
  for (uint32_t c = 0; c < count; ++c) {
    const auto h = take<uint32_t>(6);  // ops, rows, ring, width, screened, records
    need(h[1] >= 1 && h[1] <= 8 && h[3] && h[3] <= 8192 && (h[0] & SPK_SV_SAMPLE) && h[4] <= 1 && h[5] <= 1);
    auto ctl = take<SpkStepCtl>(1);
    auto out = take<uint32_t>(10);  // a guard on each side of eight slots
    const auto logits = take<float>(size_t(h[1]) * h[3]);
    const auto ids = take<uint32_t>(h[4] ? logits.size() : 0);
    const auto gens = take<SpkDraftGen>(h[5] ? 2 : 0);
    const auto logits0 = logits;
    const auto ids0 = ids;
    const auto gens0 = gens;
    need(!ctl[0].draft_records);
    const uint64_t records = h[5] ? uintptr_t(gens.data()) : 0;
    ctl[0].draft_records = records;
    SpkSampleArgs a{};
    a.ops = h[0];
    a.ctl = ctl.data();
    a.rows = h[1];
    a.ring_entries = h[2];
    a.sampled = out.data() + 1;
    if (h[4]) {
      a.cand_ids = ids.data();
      a.cand_logits = logits.data();
      a.cap = h[3];
    } else {
      a.logits = logits.data();
      a.vocab = h[3];
    }
    need(spk_k_sample_verify(&rt, &a) == SPK_OK && !rt.err[0]);
    // Bytes, since the unused slots hold NaN.
    need(!memcmp(logits.data(), logits0.data(), logits.size() * 4) && ids == ids0);
    need(!h[5] || !memcmp(gens.data(), gens0.data(), 2 * sizeof(SpkDraftGen)));
    need(ctl[0].draft_records == records);
    ctl[0].draft_records = 0;
    need(fwrite(ctl.data(), 512, 1, stdout) == 1 && fwrite(out.data(), 40, 1, stdout) == 1);
  }
  need(getchar() == EOF);
}
