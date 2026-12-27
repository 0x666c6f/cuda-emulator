// Launch the unchanged k_pick_draw on wire images made by draw.py: alone, or behind the draft head's launcher.
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ENABLE_DOUBLE_RN
#define SPARKPLUG_EMU_ENABLE_DSUB_RN
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#define SPARKPLUG_EMU_K11_FMAXF
#define SPARKPLUG_EMU_LONGLONG_AS_DOUBLE
#define SPARKPLUG_EMU_SHFL_DOWN_SYNC
#define SPARKPLUG_EMU_SHORT2
#define SPK_L2_HINTS 0 /* the consumer's switch for plain loads: the hints are inline PTX */
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#define __noinline__ __attribute__((noinline))

namespace {
alignas(128) thread_local float xs[(128u << 10) / sizeof(float)]; /* k_q2_screen's extern __shared__ */

char seen[4];  // the kernels a call of the launcher ran, a letter each
uint32_t launches;
char letter(const void* kernel);

/* The adapter's launch, with a note. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (launches == 4) emu::stop("L1 draw fixture: a fifth launch");
  seen[launches++] = letter((const void*)kernel);
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}
}  // namespace
#undef spk_launch
#define spk_launch observed_launch
#include "l1_draft_screen.cu"

namespace {
template <int... R>
bool is_screen(const void* k) { return ((k == (const void*)k_q2_screen<R>) || ...); }
char letter(const void* k) {
  return is_screen<1, 2, 3, 4>(k) ? 'S' : k == (const void*)k_q2_select ? 'C' : k == (const void*)k_rescore_mma ? 'M'
         : k == (const void*)k_rescore_u4 ? 'U' : k == (const void*)k_pick ? 'P' : k == (const void*)k_pick_draw ? 'D' : '?';
}
}  // namespace

static_assert(sizeof(SpkStepCtl) == 512 && offsetof(SpkStepCtl, draft_records) == 240 && offsetof(SpkStepCtl, draft_confidence) == 484);
static_assert(sizeof(SpkDraftGen) == 28800 && SPK_DRAFT_KEEP == 512 && SPK_M2_SCREEN_CAP == 512 && kPickThreads == 128);

static void need(bool ok) {
  if (!ok) emu::stop("L1 draw fixture invariant");
}

template <class T>
static std::vector<T> take(size_t n) {
  std::vector<T> v(n);
  need(fread(v.data(), sizeof(T), n, stdin) == n);
  return v;
}

template <class T>
static void put(const std::vector<T>& v) {
  need(fwrite(v.data(), sizeof(T), v.size(), stdout) == v.size());
}

struct Head {  // of a call of the launcher, as tests/l1_route/check.py packs it
  uint32_t v, d, cap;
  float margin;
  uint32_t draft_index, draw, flags_in;
};

int main(int argc, char** argv) {
  need(argc == 3);
  emu::require_build();
  emu::shared_region(xs, sizeof xs);
  SpkRt* rt = emu::runtime(20);
  emu::B.rng = strtoull(argv[1], nullptr, 10);
  const uint8_t fill = (uint8_t)atoi(argv[2]);
  const uint32_t cases = take<uint32_t>(1)[0];
  need(cases && cases <= 256);
  for (uint32_t c = 0; c < cases; c++) {
    const auto h = take<uint32_t>(6);  // rows, cap, drafts, first draft_index, shortlist length, bit 0 fault blocks, bit 1 launcher
    const uint32_t rows = h[0], cap = h[1], mapped = h[4];
    need(rows && rows <= 8 && cap && cap <= SPK_M2_SCREEN_CAP && h[2] && h[3] && h[2] + h[3] <= 8 && h[5] <= 2);
    auto windows = take<SpkStepCtl>(rows + 2);  // a guard block on each side
    std::vector<uint8_t> records((rows + 1) * 2 * sizeof(SpkDraftGen), fill);  // half a slot on each side
    std::vector<SpkStepCtl> faults(rows);
    memset(faults.data(), 0, rows * sizeof(SpkStepCtl));
    std::vector<uint64_t> named(rows);
    for (uint32_t r = 0; r < rows; r++) {
      named[r] = windows[r + 1].draft_records;
      if (named[r]) windows[r + 1].draft_records = (uintptr_t)records.data() + (2 * r + 1) * sizeof(SpkDraftGen);
    }
    std::vector<uint32_t> count, ids, shortlist;
    std::vector<uint32_t> logits;  // bits: some are NaN
    std::vector<uint4> weights;
    std::vector<uint16_t> x;
    Head head{};
    size_t head_bytes = 0, codes_bytes = 0;
    if (h[5] & 2) {
      head = take<Head>(1)[0];
      need(head.v && head.v <= 2048 && head.d && head.d <= 1024 && head.cap == cap && rows <= 4 && (!mapped || mapped == head.v));
      const size_t stride = spk_up(head.d / 32 * 296, 128);
      head_bytes = head.v / 16 * stride, codes_bytes = (size_t)head.v * head.d / 4;
      weights = take<uint4>((head_bytes + codes_bytes + (size_t)head.v * head.d / 16) / 16);
      x = take<uint16_t>(rows * head.d);
      shortlist = take<uint32_t>(head.v);
      emu::weights(weights.data(), weights.size() * 16);
    } else {
      count = take<uint32_t>(rows);
      ids = take<uint32_t>(rows * cap);
      logits = take<uint32_t>(rows * cap);
      shortlist = take<uint32_t>(mapped);
    }
    const auto count0 = count, ids0 = ids, logits0 = logits, shortlist0 = shortlist;
    const auto weights0 = weights;
    const auto x0 = x;
    for (uint32_t index = h[3]; index < h[3] + h[2]; index++) {
      uint32_t* out = &windows[1].window_ids[index];
      launches = 0;
      memset(seen, 0, sizeof seen);
      if (h[5] & 2) {
        std::vector<float> approx(rows * (head.v + SPK_M2_SCREEN_BLOCKS)), exact(rows * cap);
        std::vector<uint32_t> chosen(rows * cap);
        SpkHeadArgs a = {};
        a.head.dev = weights.data();
        a.head.bytes = head_bytes;
        a.head.format = SPK_FMT_INT4G32_T16;
        a.head.n = head.v;
        a.head.k = head.d;
        a.head.stride_bytes = head_bytes / (head.v / 16);
        a.q2_codes.dev = (uint8_t*)weights.data() + head_bytes;
        a.q2_codes.bytes = codes_bytes;
        a.q2_codes.format = SPK_FMT_Q2G64_CODES;
        a.q2_params.dev = (uint8_t*)weights.data() + head_bytes + codes_bytes;
        a.q2_params.bytes = codes_bytes / 4;
        a.q2_params.format = SPK_FMT_Q2G64_PARAMS;
        a.shortlist = mapped ? shortlist.data() : nullptr;
        a.x = x.data();
        a.approx = approx.data();
        a.cand_ids = chosen.data();
        a.cand_logits = exact.data();
        a.margin = head.margin;
        a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | SPK_HEAD_ARGMAX | SPK_HEAD_DRAW;  // as check_drawn
        a.reserved = SPK_M2_HEAD_DRAFT;
        a.rows = rows;
        a.cap = cap;
        a.entry_rows = 1;
        a.draft_index = index;
        a.argmax_out = out;
        a.argmax_stride = sizeof(SpkStepCtl);
        need(spk_m2_draft_head_screen(rt, &a) == SPK_OK);
      } else {
        PickP p = {};
        p.count = count.data();
        p.ids = ids.data();
        p.logits = (const float*)logits.data();
        p.out = out;
        p.shortlist = mapped ? shortlist.data() : nullptr;
        p.ctl = h[5] & 1 ? faults.data() : nullptr;
        p.count_stride = 4;
        p.cand_stride = 4ull * cap;
        p.out_stride = p.ctl_stride = sizeof(SpkStepCtl);
        p.entry_rows = 1;
        p.draft_index = index;
        emu::launch(rt, k_pick_draw, dim3(rows), dim3(kPickThreads), 0, p);
      }
      need(count == count0 && ids == ids0 && logits == logits0 && shortlist == shortlist0 && x == x0);
      need(weights.empty() || !memcmp(weights.data(), weights0.data(), weights.size() * 16));
      auto after = windows;
      for (uint32_t r = 0; r < rows; r++) {
        need(!named[r] || after[r + 1].draft_records == (uintptr_t)records.data() + (2 * r + 1) * sizeof(SpkDraftGen));
        after[r + 1].draft_records = named[r];
      }
      put(after);
      put(faults);
      put(records);
      put(std::vector<char>(seen, seen + 4));
    }
  }
  need(getchar() == EOF && !fflush(stdout));
}
