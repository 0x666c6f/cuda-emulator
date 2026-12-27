// SPDX-License-Identifier: Apache-2.0
// This process receives inputs only. The Rust scalar answers never enter the probe.
#include <algorithm>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))
#include "k14_sample.cu"

static_assert(sizeof(SpkStepCtl) == 512 && SPK_PICK_PARTS == 64 && SPK_PICK_ROWS >= 3);
static_assert(SPK_SV_SAMPLE == 1 && SPK_SV_VERIFY == 2 && SPK_SV_KEEP_MAX == 2048);

static void need(bool ok) {
  if (!ok) emu::stop("K14 row invariant failed");
}

static void read_exact(void* dst, size_t n) {
  if (fread(dst, 1, n, stdin) != n) emu::stop("short K14 input");
}

static void emit(const void* src, size_t n) { need(fwrite(src, 1, n, stdout) == n); }

int main() {
  emu::require_build();
  volatile float tiny = __uint_as_float(1);
  need(std::fegetround() == FE_TONEAREST && double(tiny) == 0x1p-149);
  static unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  Pick parts[SPK_PICK_ROWS * SPK_PICK_PARTS];
  SpkRt rt{};
  rt.sm_count = 64;  // Synthetic partition budget. No device discovery.
  rt.pick_parts = parts;
  uint32_t count;
  read_exact(&count, 4);
  need(count > 0 && count <= 55);
  while (count--) {
    uint32_t h[4];
    read_exact(h, sizeof h);
    const auto [ops, n, x, y] = h;
    if (!ops) {
      need(n == 6 || n == 1048576);
      std::vector<float> logits(n);
      read_exact(logits.data(), 4 * n);
      const auto before = logits;
      std::vector<double> out(n + 2, 0.0);
      out.front() = out.back() = -1.0;
      need(spk_m2_sample_weights(&rt, logits.data(), out.data() + 1, n, __uint_as_float(x), __uint_as_float(y)) == SPK_OK);
      need(out.front() == -1 && out.back() == -1 && !memcmp(before.data(), logits.data(), 4 * n));
      emit(out.data() + 1, 8 * n);
      continue;
    }
    need((ops == 1 || ops == 3) && n >= 1 && n <= 3 && x && x <= 262145 && y <= 17);
    struct {
      uint64_t lo;
      SpkStepCtl ctl;
      uint64_t hi;
    } guarded{91, {}, 92};
    auto& ctl = guarded.ctl;
    read_exact(&ctl, sizeof ctl);
    need(ctl.rows == n && ctl.k_drafts == n - 1 && !ctl.draft_records && !ctl.n_stop_ids);
    std::vector<float> logits(n * x);
    read_exact(logits.data(), 4 * n * x);
    const auto before = logits;
    std::vector<uint32_t> out(n + 2, 0xeeeeeeee);
    out.front() = 93;
    out.back() = 94;
    SpkSampleArgs a{};
    a.ctl = &ctl;
    a.logits = logits.data();
    a.sampled = out.data() + 1;
    a.ops = ops;
    a.rows = n;
    a.vocab = x;
    a.cap = y;
    a.ring_entries = 9;
    for (auto& p : parts) p = Pick{0, 0xfffffffeu};
    need(spk_k_sample_verify(&rt, &a) == SPK_OK);
    need(out.front() == 93 && out.back() == 94 && guarded.lo == 91 && guarded.hi == 92);
    need(!memcmp(before.data(), logits.data(), 4 * n * x));
    // Include empty/NaN-only slices: pick_none() writes UINT32_MAX.
    const unsigned slices = std::min((x + 4095) / 4096, (64 + n - 1) / n);
    for (unsigned i = 0; i < SPK_PICK_ROWS * SPK_PICK_PARTS; ++i)
      need((parts[i].id != 0xfffffffeu) == (i / 64 < n && i % 64 < slices));
    emit(out.data() + 1, 4 * n);
    emit(&ctl, sizeof ctl);
  }
  need(getchar() == EOF && !ferror(stdin) && fflush(stdout) == 0);
}
