/* route.cpp: Sparkplug's l1_draft_screen.cu on the CPU, for the calls that check.py describes.
 *
 *   l1_route INPUTS OUTPUT SEED FILL
 *
 * L1_SOURCE is a copy of the consumer's file next to a copy of its head_rescore.cuh. Only their six <<<...>>> are
 * changed, to spk_launch (check.py, CHEVRONS).
 *
 * This core has no short2, __noinline__, __shfl_down_sync, __syncthreads_or or __dsub_rn. The first two carry no
 * arithmetic and are the fixture's own. The other three have NO RESULT here: a thread that gets to one ends the process.
 * -DL1_WITHOUT_<name> leaves one out, and the compiler has to name it. */
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ENABLE_DOUBLE_RN
#define SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
#define SPK_L2_HINTS 0 /* the consumer's switch for plain loads: the hints are inline PTX */
#include <cstddef>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <cuda_emu.h> /* the adapter's */

#include "api.h"
#include "fsub_rn.h"

#ifndef L1_WITHOUT_short2
/* As CUDA's vector_types.h declares it. */
struct alignas(4) short2 {
  short x, y;
};
static inline short2 make_short2(short x, short y) { return {x, y}; }
static_assert(sizeof(short2) == 4 && offsetof(short2, y) == 2, "short2");
#endif
#ifndef L1_WITHOUT_noinline
#define __noinline__ __attribute__((noinline))
#endif
#ifndef L1_WITHOUT_shfl_down_sync
static inline float __shfl_down_sync(uint32_t, float, int) { emu::stop("l1_route: REFUSED: __shfl_down_sync"); }
#endif
#ifndef L1_WITHOUT_syncthreads_or
static inline int __syncthreads_or(int) { emu::stop("l1_route: REFUSED: __syncthreads_or"); }
#endif
#ifndef L1_WITHOUT_dsub_rn
static inline double __dsub_rn(double, double) { emu::stop("l1_route: REFUSED: __dsub_rn"); }
#endif

namespace {

alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* k_q2_screen's extern __shared__ */

struct Log {
  uint32_t n, launch[4][5]; /* kernel letter, grid.x, grid.y, threads, shared bytes */
} seen;

uint32_t letter(const void* kernel);

/* The adapter's launch, with a note. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (seen.n == 4 || grid.z != 1) emu::stop("l1_route: not a launch of the route");
  const uint32_t words[5] = {letter((const void*)kernel), grid.x, grid.y, block.x, (uint32_t)smem};
  if (words[0] == 'm') emu::stop("l1_route: REFUSED: k_rescore_mma"); /* its rounding is not shown to be the device's */
  memcpy(seen.launch[seen.n++], words, sizeof words);
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}

}  // namespace

#undef spk_launch
#define spk_launch observed_launch

#include L1_SOURCE

namespace {

uint32_t letter(const void* k) {
  return k == (const void*)k_q2_screen<2> ? 'S' : k == (const void*)k_q2_select ? 'C' : k == (const void*)k_rescore_u4 ? 'U'
         : k == (const void*)k_rescore_mma ? 'm' : k == (const void*)k_pick ? 'P' : k == (const void*)k_pick_draw ? 'D' : '?';
}

[[noreturn]] void die(const char* what) {
  fprintf(stderr, "l1_route: %s\n", what);
  exit(3);
}

/* A call of INPUTS, then its head, Q2 codes, Q2 parameters, x and shortlist. Two rows. */
struct Call {
  uint32_t v, d, cap;
  float margin;
  uint32_t draft_index, draw, flags_in;
};

constexpr size_t kGuard = 512;
constexpr uint32_t kCallRows = 2;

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
  SpkRt* rt = emu::runtime(20);
  size_t at = 0;
  auto take = [&](void* to, size_t bytes) {
    if (bytes > input.size() - at) die("INPUTS is short");
    memcpy(to, input.data() + at, bytes);
    at += bytes;
  };
  while (at < input.size()) {
    Call c;
    take(&c, sizeof c);
    const size_t stride = spk_up(c.d / 32 * 296, 128), head = c.v / 16 * stride, codes = (size_t)c.v * c.d / 4, params = (size_t)c.v * c.d / 16;
    std::vector<uint4> weights((head + codes + params) / 16);
    uint8_t* w = (uint8_t*)weights.data();
    const size_t bytes = weights.size() * 16;
    if (bytes != head + codes + params) die("weights not in sixteens");
    take(w, bytes);
    emu::weights(w, bytes);
    std::vector<uint16_t> x(kCallRows * c.d);
    std::vector<uint32_t> shortlist(c.v);
    take(x.data(), x.size() * 2);
    take(shortlist.data(), shortlist.size() * 4);
    const std::vector<uint8_t> w_before(w, w + bytes);
    const std::vector<uint16_t> x_before = x;
    const std::vector<uint32_t> shortlist_before = shortlist;

    Guarded approx(4ull * kCallRows * (c.v + SPK_M2_SCREEN_BLOCKS), fill), ids(4ull * kCallRows * c.cap, fill);
    Guarded logits(4ull * kCallRows * c.cap, fill), picks(4 * kCallRows, fill), control(sizeof(SpkStepCtl) * kCallRows, fill);
    SpkStepCtl* ctl = (SpkStepCtl*)control.data();
    for (uint32_t e = 0; e < kCallRows; e++) ctl[e].flags_in = c.flags_in, ctl[e].flags_out = 0x100u, ctl[e].draft_records = 0;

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
    a.shortlist = shortlist.data();
    a.x = x.data();
    a.approx = approx.data();
    a.cand_ids = (uint32_t*)ids.data();
    a.cand_logits = (float*)logits.data();
    a.ctl = ctl;
    a.margin = c.margin;
    a.ops = SPK_HEAD_SCREEN | (c.draw ? SPK_HEAD_DRAW : 0);
    a.rows = kCallRows;
    a.cap = c.cap;
    a.entry_rows = 1;
    a.draft_index = c.draft_index;
    a.argmax_out = c.draft_index ? &ctl[0].window_ids[c.draft_index] : (uint32_t*)picks.data();
    a.argmax_stride = c.draft_index ? sizeof(SpkStepCtl) : 0;

    seen = {};
    const uint32_t status = spk_m2_draft_head_screen(rt, &a);
    if (memcmp(w, w_before.data(), bytes) || x != x_before || shortlist != shortlist_before) die("an input changed");
    out.write((const char*)&status, 4);
    out.write((const char*)&seen, sizeof seen);
    /* Which NaN is the processor's business. */
    for (size_t i = kGuard; i < approx.all.size() - kGuard; i += 4) {
      uint32_t u;
      memcpy(&u, &approx.all[i], 4);
      if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0x7FC00000u;
      memcpy(&approx.all[i], &u, 4);
    }
    for (const Guarded* g : {&approx, &ids, &logits, &picks, &control}) out.write((const char*)g->all.data(), g->all.size());
  }
  out.close();
  return out ? 0 : 3;
}
