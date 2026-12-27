/* SPDX-License-Identifier: Apache-2.0
 *
 * screens.cpp: head screens of a batch through Sparkplug's spk_k_head_screen, in one call and entry by entry.
 *
 *   batch_screens INPUTS OUTPUT SEED FILL
 *
 * -DHEAD takes k13_screen.cu (the main head), -DDRAFT l1_draft_screen.cu (the drafter's). Each needs a build of its own:
 * both files give names of an unnamed namespace a meaning. SCREEN_SOURCE is a copy of the consumer's file next to a copy of
 * its head_rescore.cuh, and HEAD_SOURCE is its k13_head.cu as it is. check.py says what the copies change. */
#if defined(HEAD) == defined(DRAFT)
#error "-DHEAD or -DDRAFT"
#endif
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_AND_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ENABLE_DOUBLE_RN
#define SPARKPLUG_EMU_ENABLE_DSUB_RN
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#define SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_DOWN_SYNC
#define SPARKPLUG_EMU_SHFL_SYNC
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
#include "sparkplug_m2.h"

#define __noinline__ __attribute__((noinline))

[[noreturn]] static void die(const char* what) {
  fprintf(stderr, "batch_screens: %s\n", what);
  exit(3);
}

/* Links, and has no result: the C library's expf need not give CUDA's bits. No call here asks for a confidence. */
[[noreturn]] static float refused_expf(float) { die("REFUSED: expf"); }
#define expf refused_expf

namespace {

alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* the kernels' extern __shared__ */

std::vector<uint32_t> launches; /* kernel letter, grid.x, grid.y, threads, shared bytes of each */

uint32_t letter(const void* kernel);

/* The adapter's launch, with a note. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  const uint32_t name = letter((const void*)kernel);
  if (name == '?' || grid.z != 1 || block.y != 1 || block.z != 1) die("not a launch of these screens");
  launches.insert(launches.end(), {name, grid.x, grid.y, block.x, (uint32_t)smem});
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}

}  // namespace

#undef spk_launch
#define spk_launch observed_launch

#include SCREEN_SOURCE
#include HEAD_SOURCE

SpkStatus spk_linear_launch(SpkRt*, const SpkLinearArgs*, const char*, bool, bool) { die("REFUSED: the full head (K03)"); }

namespace {

template <int... R>
bool is_screen(const void* k) {
#ifdef HEAD
  return ((k == (const void*)k_head_screen<R>) || ...);
#else
  return ((k == (const void*)k_q2_screen<R>) || ...);
#endif
}

uint32_t letter(const void* k) {
  if (is_screen<1, 2, 3, 4>(k)) return 'S';
  if (k == (const void*)k_rescore_mma) return 'M';
  if (k == (const void*)k_rescore_u4) return 'U';
#ifdef HEAD
  if (k == (const void*)k_head_screen_rows<8, 2, 12> || k == (const void*)k_head_screen_rows<12, 2, 12> || k == (const void*)k_head_screen_rows<16, 2, 12> ||
      k == (const void*)k_head_screen_rows<24, 2, 8> || k == (const void*)k_head_screen_rows<32, 2, 8>)
    return 'R';
  return k == (const void*)k_head_collect ? 'C' : k == (const void*)k_head_order ? 'O' : '?';
#else
  return k == (const void*)k_q2_select ? 'C' : k == (const void*)k_pick ? 'P' : '?';
#endif
}

/* INPUTS: this, the entries and rows per entry of each shape, then head, Q2 codes, Q2 parameters, x and the shortlist. */
struct Given {
  uint32_t v, d, cap, min_rank;
  float margin;
  uint32_t shapes, rows, reserved;
};

constexpr size_t kGuard = 4096;

/* Bytes between two guards. */
struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int fill) : all(2 * kGuard + bytes, (uint8_t)fill) {}
  uint8_t* data() { return all.data() + kGuard; }
  void save(std::ofstream& out) const { out.write((const char*)all.data(), all.size()); }
  /* Every NaN as 7FC00000: which NaN is the processor's business. */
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

#ifdef HEAD
extern "C" SpkStatus spk_m2_draft_head_screen(SpkRt*, const SpkHeadArgs*) { die("REFUSED: the drafter's screen in the build of the main head"); }
constexpr bool kDraft = false;
#else
SpkStatus spk_head_q2_screen(SpkRt*, const SpkHeadArgs*) { die("REFUSED: the main head's screen in the build of the drafter's"); }
constexpr bool kDraft = true;
#endif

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
  Guarded scratch(SPK_SCREEN_SCRATCH_BYTES, fill);
  rt->screen_scratch = scratch.data();

  Given c;
  if (input.size() < sizeof c) die("INPUTS is short");
  memcpy(&c, input.data(), sizeof c);
  const size_t shapes = 8ull * c.shapes, stride = spk_up(c.d / 32 * 296, 128), head = c.v / 16 * stride, codes = (size_t)c.v * c.d / 4, params = (size_t)c.v * c.d / 16;
  const size_t weights = head + codes + params, x_bytes = (size_t)c.rows * c.d * 2, shortlist = 4ull * c.v;
  if (input.size() != sizeof c + shapes + weights + x_bytes + shortlist) die("INPUTS has another size");
  std::vector<uint32_t> shape(2 * c.shapes);
  memcpy(shape.data(), input.data() + sizeof c, shapes);
  const char* tensors = input.data() + sizeof c + shapes;
  std::vector<uint4> given((weights + 15) / 16); /* aligned for the 16-byte loads */
  uint8_t* w = (uint8_t*)given.data();
  memcpy(w, tensors, weights);
  emu::weights(w, weights);
  std::vector<uint32_t> names(c.v);
  memcpy(names.data(), tensors + weights + x_bytes, shortlist);

  for (uint32_t s = 0; s < c.shapes; s++) {
    const uint32_t entries = shape[2 * s], e = shape[2 * s + 1], rows = entries * e, pitch = c.v + (kDraft ? SPK_M2_SCREEN_BLOCKS : 0);
    if (rows > c.rows) die("INPUTS has too few activation rows");
    Guarded x((size_t)rows * c.d * 2, 0xFF); /* what lies around x is NaN */
    memcpy(x.data(), tensors + weights, (size_t)rows * c.d * 2);
    const std::vector<uint8_t> x_before = x.all;
    for (const bool alone : {false, true}) {
      Guarded approx(4ull * rows * pitch, fill), ids(4ull * rows * c.cap, fill), logits(4ull * rows * c.cap, fill);
      Guarded picks(kDraft ? 512ull * rows : 0, fill), control(sizeof(SpkStepCtl) * entries, fill);
      SpkStepCtl* ctl = (SpkStepCtl*)control.data();
      memset(ctl, 0, sizeof(SpkStepCtl) * entries);
      for (uint32_t i = 0; i < entries; i++) {
        ctl[i].position = 100 + i;
        ctl[i].flags_out = SPK_CTL_SCREEN_OVERFLOW;
        for (uint32_t& count : ctl[i].cand_count) count = 77;
      }
      launches.clear();
      const uint32_t rows_a_call = alone ? e : rows;
      for (uint32_t r = 0; r < rows; r += rows_a_call) {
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
        a.x = x.data() + (size_t)r * c.d * 2;
        a.approx = (float*)approx.data() + (size_t)r * pitch;
        a.cand_ids = (uint32_t*)ids.data() + (size_t)r * c.cap;
        a.cand_logits = (float*)logits.data() + (size_t)r * c.cap;
        a.ctl = ctl + r / e;
        a.margin = c.margin;
        a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE;
        a.rows = rows_a_call;
        a.cap = c.cap;
        a.min_rank = c.min_rank;
        a.row_sel = SPK_ROWS_ALL;
        a.entry_rows = e;
        if (kDraft) {
          a.shortlist = names.data();
          a.argmax_out = (uint32_t*)(picks.data() + 512ull * r);
          a.argmax_stride = 512;
          a.ops |= SPK_HEAD_ARGMAX;
          a.reserved = SPK_M2_HEAD_DRAFT;
        }
        rt->err[0] = 0;
        if (spk_k_head_screen(rt, &a) != SPK_OK) die(rt->err);
      }
      if (memcmp(w, tensors, weights) || x.all != x_before || memcmp(names.data(), tensors + weights + x_bytes, shortlist)) die("an input changed");
      const uint32_t n = launches.size() / 5;
      out.write((const char*)&n, 4);
      out.write((const char*)launches.data(), 4 * launches.size());
      approx.save_floats(out);
      ids.save(out);
      logits.save_floats(out);
      if (kDraft) picks.save(out);
      control.save(out);
      for (size_t i = 0; i < kGuard; i++)
        if (scratch.all[i] != (uint8_t)fill || scratch.all[scratch.all.size() - 1 - i] != (uint8_t)fill) die("a write outside the scratch of the screen");
    }
  }
  out.close();
  return out ? 0 : 3;
}
