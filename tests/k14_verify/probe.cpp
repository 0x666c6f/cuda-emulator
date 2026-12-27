// SPDX-License-Identifier: Apache-2.0
// Compile the original launcher in this translation unit. Its unused draw paths
// still require the same opt-ins as the K14 weight fixture.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_DOUBLE_RN
#define SPARKPLUG_EMU_ENABLE_DDIV_RN
#define SPARKPLUG_EMU_ENABLE_DSUB_RN
#define SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))
#include "k14_sample.cu"

static_assert(sizeof(SpkStepCtl) == 512 && offsetof(SpkStepCtl, flags_out) == 332);
static_assert(SPK_SV_SAMPLE == 1 && SPK_SV_VERIFY == 2 && SPK_SV_COUPLED == 4);
static_assert(SPK_CTL_SCREEN_OVERFLOW == 1 && SPK_CTL_STOP_HIT == 2 && SPK_CTL_NUMERIC_FAULT == 4);

static void need(bool ok) {
  if (!ok) emu::stop("K14 verification fixture invariant");
}

static void refusals(SpkRt& rt) {
  SpkStepCtl ctl{};
  uint32_t token = 77;
  auto reject = [&](SpkSampleArgs* args, const char* message) {
    SpkStepCtl before = ctl;
    rt.err[0] = 0;
    need(spk_k_sample_verify(&rt, args) == SPK_E_INVALID && !strcmp(rt.err, message));
    need(!memcmp(&before, &ctl, sizeof ctl) && token == 77);
  };
  SpkSampleArgs a{};
  a.ops = SPK_SV_VERIFY;
  a.rows = 1;
  need(spk_k_sample_verify(nullptr, &a) == SPK_E_INVALID);
  reject(nullptr, "K14: null arguments");
  a.sampled = &token;
  reject(&a, "K14: null control block or output");
  a.ctl = &ctl;
  a.sampled = nullptr;
  reject(&a, "K14: null control block or output");
  a.sampled = &token;
  for (unsigned n : {0u, 9u}) {
    a.rows = n;
    reject(&a, "K14: sample_verify handles 1..=8 rows");
  }
  a.rows = 1;
  a.ops |= SPK_SV_SAMPLE;
  reject(&a, "K14: no candidates to sample from");
  a.cand_ids = &token;
  reject(&a, "K14: no candidates to sample from");
}

static void read_bytes(void* to, size_t n) { need(fread(to, 1, n, stdin) == n); }

int main() {
  emu::require_build();
  static unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  Pick parts[SPK_PICK_ROWS * SPK_PICK_PARTS]{};
  SpkRt rt{};
  rt.sm_count = 2;
  rt.pick_parts = parts;
  refusals(rt);

  uint32_t count;
  read_bytes(&count, 4);
  need(count && count <= 1024);
  while (count--) {
    uint32_t header[4];
    read_bytes(header, sizeof header);
    const auto [ops, rows, ring, width] = header;
    need(rows >= 1 && rows <= 8 && (ops == 2 || ops == 3 || ops == 6 || ops == 7));
    need(width <= 8192 && bool(ops & SPK_SV_SAMPLE) == bool(width));
    struct {
      uint64_t before;
      SpkStepCtl ctl;
      uint64_t after;
    } guarded{91, {}, 92};
    auto& ctl = guarded.ctl;
    read_bytes(&ctl, sizeof ctl);
    need(ctl.temperature == 0 && !ctl.draft_records);
    uint32_t tokens[10] = {93};
    tokens[9] = 94;
    read_bytes(tokens + 1, 32);
    SpkSampleArgs a{};
    a.ops = ops;
    a.ctl = &ctl;
    a.rows = rows;
    a.sampled = tokens + 1;
    a.ring_entries = ring;
    std::vector<float> logits(rows * width);
    std::vector<uint32_t> ids;
    if (width) {
      read_bytes(logits.data(), logits.size() * sizeof(float));
      if (ctl.cand_count[0]) {
        for (unsigned r = 0; r < rows; ++r) need(ctl.cand_count[r] && ctl.cand_count[r] <= width);
        ids.resize(rows * width);
        read_bytes(ids.data(), ids.size() * sizeof(uint32_t));
        a.cand_logits = logits.data();
        a.cand_ids = ids.data();
        a.cap = width;
      } else {
        a.logits = logits.data();
        a.vocab = width;
      }
    }
    const auto saved_logits = logits;
    const auto saved_ids = ids;
    rt.err[0] = 0;
    need(spk_k_sample_verify(&rt, &a) == SPK_OK && !rt.err[0]);
    need(guarded.before == 91 && guarded.after == 92 && tokens[0] == 93 && tokens[9] == 94);
    need(saved_logits == logits && saved_ids == ids);
    need(fwrite(&ctl, sizeof ctl, 1, stdout) == 1 && fwrite(tokens + 1, 32, 1, stdout) == 1);
  }
  need(getchar() == EOF);
}
