/* route.cpp: Sparkplug's l1_draft_screen.cu on the CPU for heads that take k_rescore_mma, as check.py describes.
 *
 *   l1_mma_route INPUTS OUTPUT SEED FILL
 *
 * L1_SOURCE is a copy of the consumer's file next to a copy of its head_rescore.cuh. Only their six <<<...>>> are
 * changed, to spk_launch (tests/l1_route/check.py, CHEVRONS). The primitives are the core's; __noinline__ is ours. */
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

#define __noinline__ __attribute__((noinline))

/* Links, and has no result: the C library's expf need not give CUDA's bits. */
[[noreturn]] static float refused_expf(float) { emu::stop("l1_mma_route: REFUSED: expf of a draft's confidence"); }
#define expf refused_expf

namespace {

alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* k_q2_screen's extern __shared__ */

struct Log {
  uint32_t n, launch[4][5]; /* kernel letter, grid.x, grid.y, threads, shared bytes */
} seen;

uint32_t letter(const void* kernel);

/* The adapter's launch, with a note. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  const uint32_t words[5] = {letter((const void*)kernel), grid.x, grid.y, block.x, (uint32_t)smem};
  if (words[0] == 'U') emu::stop("l1_mma_route: REFUSED: k_rescore_u4 (tests/l1_route)");
  if (words[0] == 'D') emu::stop("l1_mma_route: REFUSED: k_pick_draw");
  if (words[0] == '?' || seen.n == 4 || grid.z != 1) emu::stop("l1_mma_route: not a launch of the route");
  memcpy(seen.launch[seen.n++], words, sizeof words);
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}

}  // namespace

#undef spk_launch
#define spk_launch observed_launch

#include L1_SOURCE

namespace {

template <int... R>
bool is_screen(const void* k) { return ((k == (const void*)k_q2_screen<R>) || ...); }

uint32_t letter(const void* k) {
  return is_screen<1, 2, 3, 4>(k) ? 'S' : k == (const void*)k_q2_select ? 'C' : k == (const void*)k_rescore_mma ? 'M'
         : k == (const void*)k_rescore_u4 ? 'U' : k == (const void*)k_pick ? 'P' : k == (const void*)k_pick_draw ? 'D' : '?';
}

[[noreturn]] void die(const char* what) {
  fprintf(stderr, "l1_mma_route: %s\n", what);
  exit(3);
}

/* INPUTS: this, then the head, Q2 codes, Q2 parameters, x and the shortlist. */
struct Call {
  uint32_t v, d, rows, cap;
  float margin;
  uint32_t draft_index, draw, flags_in;
};

constexpr size_t kGuard = 512;

struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int fill) : all(2 * kGuard + bytes, (uint8_t)fill) {}
  void* data() { return all.data() + kGuard; }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) die("arguments");
  std::ifstream in(argv[1], std::ios::binary);
  const std::string input((std::istreambuf_iterator<char>(in)), {});
  std::ofstream out(argv[2], std::ios::binary);
  const int fill = atoi(argv[4]);
  emu::require_build();
  emu::shared_region(xs, sizeof xs);
  emu::B.rng = strtoull(argv[3], nullptr, 10);

  Call c;
  if (input.size() < sizeof c) die("INPUTS is short");
  memcpy(&c, input.data(), sizeof c);
  const size_t stride = spk_up(c.d / 32 * 296, 128), head = c.v / 16 * stride, codes = (size_t)c.v * c.d / 4, params = (size_t)c.v * c.d / 16;
  const size_t weights = head + codes + params, x = (size_t)c.rows * c.d * 2, shortlist = (size_t)c.v * 4;
  if (input.size() != sizeof c + weights + x + shortlist) die("INPUTS has another size");
  std::vector<uint4> given((input.size() - sizeof c + 15) / 16); /* one allocation, aligned for the 16-byte loads */
  uint8_t* w = (uint8_t*)given.data();
  memcpy(w, input.data() + sizeof c, input.size() - sizeof c);
  emu::weights(w, weights);

  Guarded approx(4ull * c.rows * (c.v + SPK_M2_SCREEN_BLOCKS), fill), ids(4ull * c.rows * c.cap, fill);
  Guarded logits(4ull * c.rows * c.cap, fill), picks(4ull * c.rows, fill), control(sizeof(SpkStepCtl), fill);
  SpkStepCtl* ctl = (SpkStepCtl*)control.data();
  ctl->flags_in = c.flags_in;
  ctl->flags_out = 0x100u;

  SpkHeadArgs a = {};
  a.head.dev = w;
  a.head.bytes = head;
  a.head.format = SPK_FMT_INT4G32_T16;
  a.head.n = c.v;
  a.head.k = c.d;
  a.head.stride_bytes = stride;
  a.q2_codes.dev = w + head;
  a.q2_codes.bytes = codes;
  a.q2_codes.format = SPK_FMT_Q2G64_CODES;
  a.q2_params.dev = w + head + codes;
  a.q2_params.bytes = params;
  a.q2_params.format = SPK_FMT_Q2G64_PARAMS;
  a.x = w + weights;
  a.shortlist = (const uint32_t*)(w + weights + x);
  a.approx = approx.data();
  a.cand_ids = (uint32_t*)ids.data();
  a.cand_logits = (float*)logits.data();
  a.argmax_out = (uint32_t*)picks.data();
  a.ctl = ctl;
  a.margin = c.margin;
  a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX | (c.draw ? SPK_HEAD_DRAW : 0);
  a.rows = c.rows;
  a.cap = c.cap;
  if (c.draft_index) { /* one entry, its draft in its control block */
    a.entry_rows = 1;
    a.draft_index = c.draft_index;
    a.argmax_out = &ctl->window_ids[c.draft_index];
    a.argmax_stride = sizeof(SpkStepCtl);
  }

  const uint32_t status = spk_m2_draft_head_screen(emu::runtime(20), &a);
  if (memcmp(w, input.data() + sizeof c, input.size() - sizeof c)) die("an input changed");
  out.write((const char*)&status, 4);
  out.write((const char*)&seen, sizeof seen);
  for (const Guarded* g : {&approx, &ids, &logits, &picks, &control}) out.write((const char*)g->all.data(), g->all.size());
  out.close();
  return out ? 0 : 3;
}
