// SPDX-License-Identifier: Apache-2.0
// Sparkplug's own K14 launcher, k_pick_parts and k_sample_verify at temperature 0. See README.md.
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

static_assert(sizeof(SpkStepCtl) == 512 && sizeof(Pick) == 8 && SPK_PICK_ROWS == 8 && SPK_PICK_PARTS == 64);
static_assert(offsetof(SpkStepCtl, rows) == 16 && offsetof(SpkStepCtl, k_drafts) == 20 && offsetof(SpkStepCtl, temperature) == 88 &&
              offsetof(SpkStepCtl, top_p) == 92 && offsetof(SpkStepCtl, flags_out) == 332);

static void need(bool ok) {
  if (!ok) emu::stop("k14_pick_parts: invalid input");
}

/* The logits of the consumer's test (tests/sample.rs:475-511), each case between two gaps of 64 times 1e30. */
struct Rng {
  uint64_t s;
  uint64_t next() { return (s = s * 6364136223846793005u + 1442695040888963407u) >> 11; }
  float unit() { return (float)(next() >> 29) / 16777216.0f; }
  float bell() {
    float sum = 0;
    for (int i = 0; i < 4; i++) sum += unit();
    return sum - 2.0f;
  }
};

static int consumer(const char* path) {
  std::vector<float> all(64, 1e30f);
  Rng rng{77};
  for (size_t vocab : {4096, 8193, 65536, 196609, 262144, 262145}) {
    for (int c = 0; c < 6; c++) {
      const size_t rows = 1 + c % 3, at = all.size();
      for (size_t i = 0; i < rows * vocab; i++) all.push_back(rng.bell());
      for (size_t r = 0; r < rows; r++) {
        float* lg = &all[at + r * vocab];
        const size_t a = rng.next() % vocab, b = rng.next() % vocab;
        if (c == 0) lg[a] = lg[b] = 9.0f;
        if (c == 1) lg[vocab - 1] = 9.0f;
        if (c == 2) {
          std::fill(lg, lg + vocab, NAN);
          lg[0] = -5.0f, lg[a] = -INFINITY, lg[b] = -3.0f;
        }
        if (c == 3) lg[0] = NAN, lg[a] = 9.0f;
        if (c == 4) std::fill(lg, lg + vocab, -INFINITY);
        if (c == 5) {
          for (size_t i = 0; i < vocab; i++) lg[i] = -fabsf(lg[i]) - 1.0f;
          lg[a] = -0.0f, lg[b] = 0.0f;
        }
      }
      all.insert(all.end(), 64, 1e30f);
    }
  }
  FILE* f = fopen(path, "wb");
  need(f && fwrite(all.data(), 4, all.size(), f) == all.size() && !fclose(f));
  return 0;
}

/* probe consumer FILE    writes the logits above
 * probe FILE SEED        reads calls: SMs, rows, vocabulary, first logit, slices (0: the launcher's choice), then the control block.
 *                        Writes for each the 8 tokens, all 512 picks of the pre-pass and the control block. */
int main(int argc, char** argv) {
  need(argc == 3);
  if (!strcmp(argv[1], "consumer")) return consumer(argv[2]);
  emu::require_build();
  FILE* f = fopen(argv[1], "rb");
  need(f && !fseek(f, 0, SEEK_END));
  std::vector<float> logits(ftell(f) / 4);
  rewind(f);
  need(fread(logits.data(), 4, logits.size(), f) == logits.size() && !fclose(f));
  const std::vector<float> before = logits;
  alignas(128) static uint8_t sm[65536];
  emu::shared_region(sm, sizeof sm);
  emu::B.rng = strtoull(argv[2], nullptr, 10);

  uint32_t call[5];
  while (fread(call, 4, 5, stdin) == 5) {
    const auto [sms, rows, vocab, at, slices] = call;
    need(sms && rows && rows <= 8 && vocab && at + (uint64_t)rows * vocab + 64 <= logits.size() && slices <= 64);
    struct {
      uint64_t a[2];
      uint32_t sampled[8];
      Pick parts[512];
      SpkStepCtl ctl;
      uint64_t b[2];
    } out;
    memset((void*)&out, 0xA5, sizeof out);
    need(fread(&out.ctl, 512, 1, stdin) == 1 && out.ctl.temperature == 0.0f);
    SpkRt rt{};
    rt.sm_count = (int)sms;
    rt.pick_parts = out.parts;
    if (slices) { /* without the launcher, whose slices are never empty */
      const uint32_t per = (vocab + slices - 1) / slices;
      emu::launch(&rt, k_pick_parts, dim3(slices, rows), 1024, 0, &logits[at], vocab, per, out.parts);
      emu::launch(&rt, k_sample_verify, 1, 1024, 0, &out.ctl, nullptr, nullptr, &logits[at], out.sampled, SPK_SV_SAMPLE, rows, 0u, vocab, 9u, out.parts, slices);
    } else {
      SpkSampleArgs a{};
      a.ctl = &out.ctl;
      a.logits = &logits[at];
      a.sampled = out.sampled;
      a.ops = SPK_SV_SAMPLE;
      a.rows = rows;
      a.vocab = vocab;
      a.ring_entries = 9;
      need(spk_k_sample_verify(&rt, &a) == SPK_OK && !rt.err[0]);
    }
    for (uint64_t g : {out.a[0], out.a[1], out.b[0], out.b[1]}) need(g == 0xA5A5A5A5A5A5A5A5u);
    need(fwrite(out.sampled, 32 + 4096 + 512, 1, stdout) == 1);
  }
  need(feof(stdin) && !memcmp(before.data(), logits.data(), 4 * logits.size()));
  return fflush(stdout) ? 2 : 0;
}
