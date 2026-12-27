/* launch.cpp: Sparkplug's k13_head.cu on the CPU, for the launches that check.py describes.
 *
 *   k13_head_post INPUTS OUTPUT SEED FILL
 *
 * The launcher spk_k_head_screen and the kernel k_head_post are the consumer's, unmodified. atomicOr is the
 * core's: a core without it does not compile this. The three launchers of other kernels that K13 calls are
 * STUBS, between the lines that say so. They stand in for no kernel's results:
 *
 *   spk_linear_launch          K03. Stores the logits of INPUTS and records what the launcher asked for.
 *   spk_head_q2_screen         k13_screen.cu. Recorded only.
 *   spk_m2_draft_head_screen   l1_draft_screen.cu. Recorded only.
 *
 * -DK13_LINK_GATE leaves all three out: the link has to name them. */
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#include <fstream>
#include <iterator>
#include <string>

#include <cuda_emu.h> /* the adapter's */

#include "sparkplug_m2.h"

namespace {

[[noreturn]] void die(const std::string& what) {
  fprintf(stderr, "k13_head_post: %s\n", what.c_str());
  exit(3);
}

/* A case of INPUTS: these words, then the logits [total, vocab], then a shortlist of vocab ids if it has one. */
struct Case {
  uint32_t vocab, rows, total, row_sel, ops, reserved, sms, stride, commit, flags, has, linear, screen, draft, picks;
};
enum { HAS_CTL = 1, HAS_SHORTLIST = 2, HAS_ARGMAX = 4, HAS_LOGITS = 8, HAS_ARGS = 16, HAS_RT = 32 };

/* What a launch was seen to do; OUTPUT gets it as it is. */
struct Seen {
  char events[8];      /* in order: L(inear), P(ost), Q(2 screen), D(raft screen) */
  uint32_t linear[17]; /* the arguments of L */
  uint32_t grid[3];    /* blocks, threads, shared bytes of P */
};

Case now;
Seen seen;
const float* given;
const SpkHeadArgs* asked;
SpkRt* runtime;

void event(char c) {
  const size_t n = strlen(seen.events);
  if (n + 1 >= sizeof seen.events) die("too many calls");
  seen.events[n] = c;
}

/* The adapter's launch, with a note of the grid. */
template <class... K, class... A>
void observed_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  event('P');
  if (rt != runtime || grid.y != 1 || grid.z != 1) die("the launch has another runtime or grid");
  seen.grid[0] = grid.x;
  seen.grid[1] = block.x;
  seen.grid[2] = (uint32_t)smem;
  emu::launch(rt, kernel, grid, block, smem, std::forward<A>(args)...);
}

}  // namespace

#undef spk_launch
#define spk_launch observed_launch

#include K13_SOURCE

#ifndef K13_LINK_GATE
/* ---- STUBS: the other launchers ---- */
SpkStatus spk_linear_launch(SpkRt* rt, const SpkLinearArgs* a, const char* what, bool steps, bool router_gate) {
  event('L');
  uint32_t clamp;
  memcpy(&clamp, &a->clamp, 4);
  const uint32_t words[17] = {rt == runtime, !memcmp(&a->w, &asked->head, sizeof a->w), a->x == asked->x, a->y == asked->logits,
                              a->ctl == asked->ctl, a->add == nullptr, (uint32_t)a->wht_sign_mask, (uint32_t)(a->wht_sign_mask >> 32),
                              clamp, a->epilogue, a->rows, a->row_sel, a->ksplit, a->reserved, !strcmp(what, "K13"), steps, router_gate};
  memcpy(seen.linear, words, sizeof words);
  if (now.linear != SPK_OK) return spk_fail(rt, (SpkStatus)now.linear, "STUB linear");
  const bool commit = a->row_sel == SPK_ROWS_COMMIT; /* K03 stores row r at r * N, the committed one too */
  const size_t first = commit ? a->ctl->commit_row : 0u, count = commit ? 1u : a->rows, n = a->w.n;
  memcpy((float*)a->y + first * n, given + first * n, count * n * sizeof(float));
  return SPK_OK;
}

SpkStatus spk_head_q2_screen(SpkRt* rt, const SpkHeadArgs* a) {
  event('Q');
  if (rt != runtime || a != asked) die("the Q2 screen got other arguments");
  return now.screen == SPK_OK ? SPK_OK : spk_fail(rt, (SpkStatus)now.screen, "STUB screen");
}

extern "C" SpkStatus spk_m2_draft_head_screen(SpkRt* rt, const SpkHeadArgs* a) {
  event('D');
  if (rt != runtime || a != asked) die("the draft screen got other arguments");
  return now.draft == SPK_OK ? SPK_OK : spk_fail(rt, (SpkStatus)now.draft, "STUB draft");
}
/* ---- end of STUBS ---- */
#endif

namespace {

constexpr size_t kGuard = 512;

/* Bytes between two guards. */
struct Guarded {
  std::vector<uint8_t> all;
  Guarded(size_t bytes, int guard, int fill) : all(2 * kGuard + bytes, (uint8_t)guard) { memset(data(), fill, bytes); }
  uint8_t* data() { return all.data() + kGuard; }
  void save(std::ofstream& out) const { out.write((const char*)all.data(), all.size()); }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) die("arguments");
  std::ifstream in(argv[1], std::ios::binary);
  const std::string input((std::istreambuf_iterator<char>(in)), {});
  std::ofstream out(argv[2], std::ios::binary);
  const int fill = atoi(argv[4]);
  static thread_local uint8_t shared[4096]; /* the kernel asks for none: room for the emulator's guard */
  emu::shared_region(shared, sizeof shared);
  emu::B.rng = strtoull(argv[3], nullptr, 10);

  size_t at = 0;
  auto take = [&](void* to, size_t bytes) {
    if (bytes > input.size() - at) die("INPUTS is short");
    if (bytes) memcpy(to, input.data() + at, bytes);
    at += bytes;
  };
  while (at < input.size()) {
    take(&now, sizeof now);
    const size_t v = now.vocab;
    std::vector<float> logits(now.total * v);
    std::vector<uint32_t> shortlist(now.has & HAS_SHORTLIST ? v : 0);
    take(logits.data(), logits.size() * 4);
    take(shortlist.data(), shortlist.size() * 4);
    const std::vector<uint32_t> ids = shortlist;
    given = logits.data();
    seen = {};

    /* The guards of the logits are NaN, so a read past them raises the fault. Rows a commit call does not
     * compute are there from before. */
    Guarded y(logits.size() * 4, 0xFF, fill), picks(now.picks * 4ull, fill, fill), control(sizeof(SpkStepCtl), fill, fill);
    if (now.row_sel == SPK_ROWS_COMMIT)
      for (size_t r = 0; r < now.total; r++)
        if (r != now.commit) memcpy(y.data() + r * v * 4, given + r * v, v * 4);
    SpkStepCtl* ctl = (SpkStepCtl*)control.data();
    ctl->commit_row = now.commit;
    ctl->flags_out = now.flags;

    uint32_t weights[4], activations[4];
    SpkHeadArgs a = {};
    a.head.dev = weights; /* nothing reads it: the stub compares the descriptor */
    a.head.bytes = 0x123456789ull;
    a.head.format = SPK_FMT_INT4G32_T16;
    a.head.n = now.vocab;
    a.head.k = 512;
    a.head.group = 32;
    a.head.tile_rows = 16;
    a.head.stride_bytes = 4736;
    a.head.sub_offsets[1] = 4096;
    a.x = activations;
    a.logits = now.has & HAS_LOGITS ? y.data() : nullptr;
    a.shortlist = now.has & HAS_SHORTLIST ? shortlist.data() : nullptr;
    a.argmax_out = now.has & HAS_ARGMAX ? (uint32_t*)picks.data() : nullptr;
    a.ctl = now.has & HAS_CTL ? ctl : nullptr;
    a.ops = now.ops;
    a.rows = now.rows;
    a.row_sel = now.row_sel;
    a.reserved = now.reserved;
    a.argmax_stride = now.stride;
    const SpkHeadArgs before = a;
    asked = &a;
    runtime = emu::runtime((int)now.sms);

    const uint32_t status = spk_k_head_screen(now.has & HAS_RT ? runtime : nullptr, now.has & HAS_ARGS ? &a : nullptr);
    if (memcmp((const void*)&a, (const void*)&before, sizeof a) || ids != shortlist) die("an input changed");
    char error[64] = {};
    snprintf(error, sizeof error, "%.63s", runtime->err);
    out.write((const char*)&status, 4);
    out.write(error, sizeof error);
    out.write((const char*)&seen, sizeof seen);
    y.save(out);
    picks.save(out);
    control.save(out);
  }
  out.close();
  return out ? 0 : 3;
}
