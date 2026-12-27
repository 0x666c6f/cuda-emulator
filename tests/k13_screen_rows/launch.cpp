/* launch.cpp: runs the calls that check.py describes through Sparkplug's spk_k_head_screen (k13_head.cu).
 *
 *   k13_screen_rows INPUTS OUTPUT SEED FILL
 *
 * K03 and the drafter's screen are not part of this. A call that gets to one of them ends the process with exit 5.
 * -DK13_LINK_GATE leaves those two refusals out: the link has to name both. */
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#include <fstream>
#include <iterator>
#include <string>

#include <cuda_emu.h> /* the adapter's */

#include "api.h"
#include "screen_log.h"
#include "sparkplug_m2.h"

#include K13_HEAD_SOURCE

#ifndef K13_LINK_GATE
[[noreturn]] static void refuse(const char* what) {
  fprintf(stderr, "k13_screen_rows: REFUSED: %s is not linked\n", what);
  exit(5);
}
SpkStatus spk_linear_launch(SpkRt*, const SpkLinearArgs*, const char*, bool, bool) { refuse("spk_linear_launch (K03)"); }
extern "C" SpkStatus spk_m2_draft_head_screen(SpkRt*, const SpkHeadArgs*) { refuse("spk_m2_draft_head_screen (L1)"); }
#endif

namespace {

[[noreturn]] void die(const char* what) {
  fprintf(stderr, "k13_screen_rows: %s\n", what);
  exit(3);
}

/* A call of INPUTS: these words, a flags_out per entry, then head, codes, params and x. The *_bytes are what follows;
 * head_stride and q2_bytes are what the descriptors say. */
struct Call {
  uint32_t v, d, rows, entry_rows, cap, min_rank;
  float margin;
  uint32_t ops, row_sel, head_stride, q2_bytes, entries, head_bytes, codes_bytes, params_bytes, x_bytes;
};

constexpr size_t kGuard = 512;

/* Bytes between two guards. */
struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int fill) : all(2 * kGuard + bytes, (uint8_t)fill) {}
  uint8_t* data() { return all.data() + kGuard; }
  void save(std::ofstream& out) const { out.write((const char*)all.data(), all.size()); }
  /* FP32 words, every NaN as 7FC00000: which NaN is the processor's business. */
  void save_floats(std::ofstream& out) {
    for (size_t i = kGuard; i < all.size() - kGuard; i += 4) {
      uint32_t u;
      memcpy(&u, &all[i], 4);
      if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0x7FC00000u;
      memcpy(&all[i], &u, 4);
    }
    save(out);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) die("arguments");
  std::ifstream in(argv[1], std::ios::binary);
  const std::string input((std::istreambuf_iterator<char>(in)), {});
  std::ofstream out(argv[2], std::ios::binary);
  const int fill = atoi(argv[4]);
  emu::require_build();
  screen_shared();
  emu::B.rng = strtoull(argv[3], nullptr, 10);
  SpkRt* rt = emu::runtime(20);

  size_t at = 0;
  auto take = [&](void* to, size_t bytes) {
    if (bytes > input.size() - at) die("INPUTS is short");
    if (bytes) memcpy(to, input.data() + at, bytes);
    at += bytes;
  };
  while (at < input.size()) {
    Call c;
    take(&c, sizeof c);
    std::vector<uint32_t> flags(c.entries);
    take(flags.data(), flags.size() * 4);

    /* One region for the weights, which the emulator bounds. The parameters are last: past them is outside. */
    const size_t codes_at = spk_up(c.head_bytes, 16), params_at = spk_up(codes_at + c.codes_bytes, 16), arena = params_at + c.params_bytes;
    std::vector<uint4> weights(arena / 16 + 1);
    uint8_t* w = (uint8_t*)weights.data();
    take(w, c.head_bytes);
    take(w + codes_at, c.codes_bytes);
    take(w + params_at, c.params_bytes);
    const std::vector<uint8_t> weights_before(w, w + arena);
    emu::weights(w, arena);
    /* What lies around x is NaN. */
    Guarded x(c.x_bytes, 0xFF);
    take(x.data(), c.x_bytes);
    const std::vector<uint8_t> x_before = x.all;

    Guarded approx(4ull * c.rows * c.v, fill), ids(4ull * c.rows * c.cap, fill), logits(4ull * c.rows * c.cap, fill);
    Guarded control(sizeof(SpkStepCtl) * c.entries, fill), scratch(SPK_SCREEN_SCRATCH_BYTES, fill);
    SpkStepCtl* ctl = (SpkStepCtl*)control.data();
    for (uint32_t e = 0; e < c.entries; e++) ctl[e].flags_out = flags[e];
    rt->screen_scratch = scratch.data();
    rt->err[0] = 0;
    screen_log = {};

    SpkHeadArgs a = {};
    a.head.dev = w;
    a.head.bytes = c.head_bytes;
    a.head.format = SPK_FMT_INT4G32_T16;
    a.head.n = c.v;
    a.head.k = c.d;
    a.head.group = 32;
    a.head.tile_rows = 16;
    a.head.stride_bytes = c.head_stride;
    a.q2_codes.dev = w + codes_at;
    a.q2_codes.bytes = c.q2_bytes;
    a.q2_codes.format = SPK_FMT_Q2G64_CODES;
    a.q2_params.dev = w + params_at;
    a.q2_params.bytes = c.params_bytes;
    a.q2_params.format = SPK_FMT_Q2G64_PARAMS;
    a.x = x.data();
    a.logits = approx.data(); /* the full head needs one before it gets to K03, which is refused */
    a.approx = approx.data();
    a.cand_ids = (uint32_t*)ids.data();
    a.cand_logits = (float*)logits.data();
    a.ctl = ctl;
    a.margin = c.margin;
    a.ops = c.ops;
    a.rows = c.rows;
    a.cap = c.cap;
    a.min_rank = c.min_rank;
    a.row_sel = c.row_sel;
    a.entry_rows = c.entry_rows;
    const SpkHeadArgs before = a;
    const uint32_t status = spk_k_head_screen(rt, &a);
    if (memcmp((const void*)&a, (const void*)&before, sizeof a) || memcmp(w, weights_before.data(), arena) || x.all != x_before)
      die("an input changed");

    char error[96] = {};
    snprintf(error, sizeof error, "%.95s", rt->err);
    out.write((const char*)&status, 4);
    out.write(error, sizeof error);
    out.write((const char*)&screen_log, sizeof screen_log);
    approx.save_floats(out);
    ids.save(out);
    logits.save_floats(out);
    control.save(out);
    out.write((const char*)scratch.all.data(), kGuard);
    out.write((const char*)scratch.all.data() + scratch.all.size() - kGuard, kGuard);
  }
  out.close();
  return out ? 0 : 3;
}
