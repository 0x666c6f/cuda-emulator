/* route.cpp: the device calls of a case of Sparkplug's tests/m2_l1.rs, on the CPU.
 *
 *   route INPUTS OUTPUT SEED FILL
 *
 * First the draft head's screen of all activation rows (spk_m2_draft_head_screen), then the full head on the same tensors
 * (spk_k_head_screen), whose numbers the candidates' have to be: Call::at_once rows in a call, one or all. L1_COPY is a
 * copy of the consumer's l1_draft_screen.cu next to a copy of its head_rescore.cuh. Only their six <<<...>>> are changed, to spk_launch (tests/l1_route/check.py, CHEVRONS). K13, K03 and K04
 * are linked as tests/k13_k03_route builds them, with its log and its refusals (launches.h). __noinline__ is ours. */
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ENABLE_DOUBLE_RN
#define SPARKPLUG_EMU_ENABLE_DSUB_RN
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#define SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
#define SPARKPLUG_EMU_SHFL_DOWN_SYNC
#define SPARKPLUG_EMU_SHORT2
#define SPK_L2_HINTS 0 /* the consumer's switch for plain loads: the hints are inline PTX */
#include <cmath>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_emu.h> /* the adapter's */

#include "api.h"
#include "fsub_rn.h"
#include "launches.h"

#define __noinline__ __attribute__((noinline))

RouteLog route_log;

/* Links, and has no result: the C library's expf need not give CUDA's bits. */
[[noreturn]] static float refused_expf(float) { route_refuse("expf"); }
#define expf refused_expf

namespace {
alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* k_q2_screen's extern __shared__ */
}
static void draft_region() { emu::shared_region(xs, sizeof xs); }

#undef spk_launch
#define spk_launch(...) route_launch("k_q2_screen<R> k_q2_select k_rescore_u4 k_pick", draft_region, #__VA_ARGS__, __VA_ARGS__)

#include L1_COPY

namespace {

[[noreturn]] void die(const char* what) {
  fprintf(stderr, "l1_twelve_and_nan_rows: %s\n", what);
  exit(3);
}

/* INPUTS: this, then the head, Q2 codes, Q2 parameters, activation rows, the shortlist and the control block. */
struct Call {
  uint32_t v, d, rows, cap;
  float margin;
  uint32_t shortlist, at_once; /* does the call name the shortlist; activation rows in a call of the full head */
};

constexpr size_t kGuard = 512;

struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int fill) : all(2 * kGuard + bytes, (uint8_t)fill) {}
  void* data() { return all.data() + kGuard; }
  /* Any NaN is written as 0x7FC00000, as the routes in tests/l1_route and tests/k13_k03_route do and as `same` in m2_l1.rs asks. */
  void one_nan() {
    for (size_t i = kGuard; i < all.size() - kGuard; i += 4) {
      uint32_t u;
      memcpy(&u, &all[i], 4);
      if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0x7FC00000u;
      memcpy(&all[i], &u, 4);
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) die("arguments");
  std::ifstream in(argv[1], std::ios::binary);
  const std::string input((std::istreambuf_iterator<char>(in)), {});
  const int fill = atoi(argv[4]);
  emu::require_build();
  emu::shared_region(xs, sizeof xs);
  emu::B.rng = strtoull(argv[3], nullptr, 10);

  Call c;
  if (input.size() < sizeof c) die("INPUTS is short");
  memcpy(&c, input.data(), sizeof c);
  const size_t stride = spk_up(c.d / 32 * 296, 128), head = c.v / 16 * stride, codes = (size_t)c.v * c.d / 4, params = (size_t)c.v * c.d / 16;
  const size_t weights = head + codes + params, x = (size_t)c.rows * c.d * 2, shortlist = (size_t)c.v * 4, given_bytes = weights + x + shortlist;
  if (input.size() != sizeof c + given_bytes + sizeof(SpkStepCtl)) die("INPUTS has another size");
  if (c.at_once != 1 && c.at_once != c.rows) die("INPUTS asks for another full head");
  std::vector<uint4> given((given_bytes + 15) / 16); /* one allocation, aligned for the 16-byte loads */
  uint8_t* w = (uint8_t*)given.data();
  memcpy(w, input.data() + sizeof c, given_bytes);
  emu::weights(w, weights);

  const size_t m = c.rows;
  Guarded approx(4 * m * (c.v + SPK_M2_SCREEN_BLOCKS), fill), ids(4 * m * c.cap, fill), logits(4 * m * c.cap, fill), pick(4 * m, fill);
  Guarded control(sizeof(SpkStepCtl), fill), full_logits(4 * m * c.v, fill), full_pick(4 * m, fill);
  memcpy(control.data(), input.data() + sizeof c + given_bytes, sizeof(SpkStepCtl));

  /* `place` in tests/m2_l1.rs: one control block for all rows, neither entry_rows nor a stride */
  SpkHeadArgs a = {};
  a.head.dev = w;
  a.head.bytes = head;
  a.head.format = SPK_FMT_INT4G32_T16;
  a.head.n = c.v;
  a.head.k = c.d;
  a.head.group = 32;
  a.head.tile_rows = 16;
  a.head.stride_bytes = stride;
  a.q2_codes.dev = w + head;
  a.q2_codes.bytes = codes;
  a.q2_codes.format = SPK_FMT_Q2G64_CODES;
  a.q2_params.dev = w + head + codes;
  a.q2_params.bytes = params;
  a.q2_params.format = SPK_FMT_Q2G64_PARAMS;
  for (auto* q2 : {&a.q2_codes, &a.q2_params}) q2->n = c.v, q2->k = c.d, q2->group = 64, q2->tile_rows = 16;
  a.x = w + weights;
  a.shortlist = c.shortlist ? (const uint32_t*)(w + weights + x) : nullptr;
  a.approx = approx.data();
  a.cand_ids = (uint32_t*)ids.data();
  a.cand_logits = (float*)logits.data();
  a.argmax_out = (uint32_t*)pick.data();
  a.ctl = (SpkStepCtl*)control.data();
  a.margin = c.margin;
  a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX;
  a.rows = c.rows;
  a.cap = c.cap;

  /* `full_head` there: no control block, and no other field */
  SpkHeadArgs f = {};
  f.head = a.head;
  f.shortlist = a.shortlist;
  f.ops = SPK_HEAD_FULL | SPK_HEAD_ARGMAX;
  f.rows = c.at_once;

  SpkRt* rt = emu::runtime(20);
  if (spk_m2_draft_head_screen(rt, &a)) die(rt->err);
  for (size_t r = 0; r < m; r += c.at_once) {
    f.x = w + weights + r * c.d * 2;
    f.logits = (float*)full_logits.data() + r * c.v;
    f.argmax_out = (uint32_t*)full_pick.data() + r;
    if (spk_k_head_screen(rt, &f)) die(rt->err);
  }
  if (memcmp(w, input.data() + sizeof c, given_bytes)) die("an input changed");
  for (Guarded* g : {&approx, &logits, &full_logits}) g->one_nan();
  std::ofstream out(argv[2], std::ios::binary);
  for (const Guarded* g : {&approx, &ids, &logits, &pick, &control, &full_logits, &full_pick}) out.write((const char*)g->all.data(), g->all.size());
  out << route_log.text;
  out.close();
  return out ? 0 : 3;
}
