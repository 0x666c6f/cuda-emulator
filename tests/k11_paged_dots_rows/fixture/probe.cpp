// SPDX-License-Identifier: Apache-2.0
// SHORT batched and prefill adapter. Only launch transport is replaced.
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_CLZ
#define SPARKPLUG_EMU_K11_FMAXF
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#include <cstring>
#include <vector>
#define __align__(n) __attribute__((aligned(n)))

namespace {
alignas(64) thread_local uint32_t xs[128 + 4096 / 4];
thread_local uint32_t keysm[1], smw[1];
alignas(8) thread_local uint32_t selsm[1];
thread_local float sm[1];
unsigned launches, rows;
template<class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const bool dot = launches == 0;
  if (launches++ >= 2 || strcmp(name, dot ? "k_dsa_dots_rows" : "k_dsa_append") ||
      grid.x != (dot ? 3u : rows) || grid.y != (dot ? (rows + 3) / 4 : 1u) || grid.z != 1 ||
      block.x != 256 || block.y != 1 || block.z != 1 || bytes != (dot ? 512u : 0u))
    emu::stop("unexpected launch");
  emu::run_grid(grid, block, bytes, [&] { kernel(args...); });
}
}
#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#include "k11_dsa.cu"

namespace {
constexpr unsigned guard = 64;
struct Buffer {
  std::vector<unsigned char> data, before;
  explicit Buffer(size_t bytes, bool input=false) : data(bytes + 2 * guard, 0xa5) {
    if (input && fread(ptr(), 1, bytes, stdin) != bytes) emu::stop("short input");
    before = data;
  }
  unsigned char* ptr() { return data.data() + guard; }
  void check() const { if (data != before) emu::stop("input changed"); }
  void emit() const {
    if (fwrite(data.data(), 1, data.size(), stdout) != data.size()) emu::stop("write");
  }
};

static_assert(sizeof(SpkStepCtl) == 512 && sizeof(SpkSlotView) == 296 && SPK_KV_PAGE_SHIFT == 8);

void test(SpkRt* rt, unsigned layout) {
  // 0..2 are the batch layouts. 3 is the one-slot shuffled prefill control.
  const bool batch = layout != 3;
  rows = batch ? 9 : 333;
  const unsigned slots = batch ? 3 : 1;
  const unsigned arenas = layout < 2 ? slots : 1;
  const unsigned records = (layout < 2 ? 6 : 6 * slots + 3) * 256;
  Buffer tables(128 * slots, true), w(18 * 64 * 2, true), qn(128 * 2, true), kn(32 * 2, true);
  emu::weights(w.ptr(), 18 * 64 * 2);
  std::vector<Buffer> kv, ik;
  for (unsigned j = 0; j < arenas * 2; ++j) {
    kv.emplace_back(records * 336);
    ik.emplace_back(records * 20);
  }
  Buffer scratch(24 * 1536 * 4);
  const unsigned starts[] = {255, 766, 768};
  for (unsigned step = 0; step < (batch ? 2u : 1u); ++step) {
    SpkStepCtl ctl[3]{};
    SpkSlotView views[3]{};
    for (unsigned e = 0; e < slots; ++e) {
      const unsigned s = step ? (e + 2) % 3 : e;
      ctl[e].position = starts[s] + 3 * step;
      ctl[e].rows = 3;
      ctl[e].slot_id = s;
      auto& v = views[e];
      v.capacity_tokens = 1536;
      v.kv_layers = 2;
      if (layout) v.page_table = reinterpret_cast<const uint32_t*>(tables.ptr() + 128 * s);
      for (unsigned l = 0; l < 2; ++l) {
        const unsigned j = (arenas == 1 ? 0 : 2 * s) + l;
        v.kv_rows[l] = kv[j].ptr();
        v.index_keys[l] = ik[j].ptr();
      }
    }
    unsigned char saved[sizeof views], control[sizeof ctl];
    memcpy(saved, views, sizeof views);
    memcpy(control, ctl, sizeof ctl);
    for (unsigned layer = 0; layer < (batch ? 2u : 1u); ++layer) {
      Buffer qkv(rows * 800 * 2, true), x(rows * 64 * 2, true), head(rows * 8), ln(rows * 128);
      SpkDsaIndexArgs a{};
      a.ctl = batch ? ctl : nullptr;
      a.slot = views;
      a.from_ctl = batch;
      a.entry_rows = batch ? 3 : 0;
      a.ops = SPK_DSA_APPEND;
      a.qkv = qkv.ptr(); a.x = x.ptr(); a.q_norm = qn.ptr(); a.k_norm = kn.ptr();
      a.wk_wp.dev = w.ptr(); a.wk_wp.format = SPK_FMT_RAW_BF16;
      a.wk_wp.n = 18; a.wk_wp.k = 64; a.wk_wp.bytes = 18*64*2;
      a.rows = rows; a.kv_layer = layer; a.topk = 300; a.row_sel = SPK_ROWS_ALL;
      a.q_heads = 3; a.head_dim = 160; a.idx_heads = 2; a.idx_dim = 16;
      a.scores = scratch.ptr(); a.scores_rows = 24; a.scores_stride = 1536;
      a.head_w = head.ptr(); a.x_ln = ln.ptr();
      launches = 0;
      if (!layout && !step && !layer) {
        auto refuse = [&](SpkDsaIndexArgs bad, const char* message) {
          if (spk_k_dsa_index(rt, &bad) != SPK_E_INVALID || launches || !strstr(rt->err, message))
            emu::stop("missing prelaunch refusal");
          rt->err[0] = 0;
          for (auto& b : kv) b.check();
          for (auto& b : ik) b.check();
          for (auto* b : {&head, &ln, &scratch}) b->check();
        };
        auto bad = a;
        bad.rows = 8;
        refuse(bad, "8 rows are not up to");
        bad = a; bad.rows = 51;
        refuse(bad, "51 rows are not up to");
        bad = a; bad.row_sel = SPK_ROWS_COMMIT;
        refuse(bad, "9 rows are not up to");
        bad = a; bad.ctl = nullptr;
        refuse(bad, "null ctl");
        bad = a; bad.slot = nullptr;
        refuse(bad, "needs the active-slot record");
      }
      if (spk_k_dsa_index(rt, &a) != SPK_OK || launches != 2) emu::stop("append failed");
      for (auto* b : {&qkv, &x, &tables, &w, &qn, &kn}) b->check();
      if (memcmp(saved, views, sizeof views) || memcmp(control, ctl, sizeof ctl)) emu::stop("record changed");
      for (unsigned j = 0; j < kv.size(); ++j) {
        kv[j].emit();
        ik[j].emit();
      }
      head.emit();
      ln.emit();
      scratch.emit();
    }
  }
}
}  // namespace
int main() {
  emu::require_build();
  emu::shared_region(xs, sizeof xs);
  SpkRt* rt = emu::runtime(20);
  emu::B.rng = 133;
  for (unsigned layout = 0; layout < 4; ++layout) test(rt, layout);
  if (getchar() != EOF || ferror(stdin) || fflush(stdout)) emu::stop("fixture stream");
}
