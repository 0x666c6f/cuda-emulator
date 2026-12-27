/* entry.inc: what tests/l1_route/route.cpp includes as its L1_SOURCE here. It takes in the consumer's file (L1_COPY), and
 * where the driver calls L1 it calls K13's spk_k_head_screen three times on the same head and activations:
 *
 *   1. FULL, one row, all rows: logits row 0
 *   2. FULL, two rows, SPK_ROWS_COMMIT with commit_row 1: logits row 1
 *   3. SCREEN with SPK_M2_HEAD_DRAFT, the driver's own call: L1 for both rows
 *
 * ROUTE_FULL names the file for what 1 and 2 wrote and for the log of all launches. ROUTE_CALL changes the calls:
 * "no argmax"; "rows N", 1 asks for N rows; "screen", 1 also asks for K13's own screen; "draft only", 3 alone. */
#include <cmath>

#include "launches.h"

RouteLog route_log;

/* The C library's expf is not CUDA's. */
[[noreturn]] static float refused_expf(float) { route_refuse("expf"); }
#define expf refused_expf

static void draft_region() { emu::shared_region(xs, sizeof xs); }

/* The driver keeps its own log too, by kernel. */
template <class... K, class... A>
static void draft_launch(const char* call, SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  route_launch("k_q2_screen<R> k_q2_select k_rescore_u4 k_pick", draft_region, call, rt, kernel, grid, block, smem, std::forward<A>(args)...);
  const uint32_t words[5] = {letter((const void*)kernel), grid.x, grid.y, block.x, (uint32_t)smem};
  if (seen.n == 4) emu::stop("k13_k03_route: not a launch of the route");
  memcpy(seen.launch[seen.n++], words, sizeof words);
}
#undef spk_launch
#define spk_launch(...) draft_launch(#__VA_ARGS__, __VA_ARGS__)

#include L1_COPY

static SpkStatus through_k13(SpkRt* rt, SpkHeadArgs* a) {
  const char* set = getenv("ROUTE_CALL");
  const std::string call = set ? set : "";
  const uint32_t rows = call.compare(0, 5, "rows ") ? 1u : (uint32_t)atoi(call.c_str() + 5);
  const uint32_t v = a->head.n, held = rows > 2u ? rows : 2u;
  const uint8_t fill = *(const uint8_t*)a->cand_logits; /* the driver's, not yet written */
  std::vector<uint8_t> logits(2 * 512 + 4ull * held * v, fill), picks(2 * 512 + 4 * 2, fill), control(2 * 512 + 2 * sizeof(SpkStepCtl), fill);
  SpkStepCtl* ctl = (SpkStepCtl*)(control.data() + 512);
  uint32_t status[3] = {};

  for (uint32_t c = call == "draft only" ? 2 : 0; c < 2; c++) {
    ctl[c].commit_row = 1; /* call 1 must not look at it */
    ctl[c].flags_out = 0x100u;
    SpkHeadArgs f = *a;
    f.ops = SPK_HEAD_FULL | (call == "no argmax" ? 0 : SPK_HEAD_ARGMAX) | (call == "screen" ? SPK_HEAD_SCREEN : 0);
    f.rows = c ? 2u : rows;
    f.row_sel = c ? SPK_ROWS_COMMIT : SPK_ROWS_ALL;
    f.logits = (float*)(logits.data() + 512);
    f.argmax_out = (uint32_t*)(picks.data() + 512);
    f.argmax_stride = 0;
    f.draft_index = 0;
    f.ctl = &ctl[c];
    status[c] = spk_k_head_screen(rt, &f);
    if (status[c]) fprintf(stderr, "%s\n", rt->err);
  }
  a->reserved = SPK_M2_HEAD_DRAFT;
  status[2] = spk_k_head_screen(rt, a);
  if (status[2]) fprintf(stderr, "%s\n", rt->err);

  for (size_t i = 512; i < logits.size() - 512; i += 4) { /* which NaN is the processor's business */
    uint32_t u;
    memcpy(&u, &logits[i], 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0x7FC00000u;
    memcpy(&logits[i], &u, 4);
  }
  std::ofstream out(getenv("ROUTE_FULL"), std::ios::binary | std::ios::app);
  out.write((const char*)status, sizeof status);
  for (const std::vector<uint8_t>* g : {&logits, &picks, &control}) out.write((const char*)g->data(), g->size());
  out << route_log.text;
  out.close();
  if (!out) emu::stop("k13_k03_route: ROUTE_FULL cannot be written");
  return (SpkStatus)status[2];
}
#define spk_m2_draft_head_screen through_k13
