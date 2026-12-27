// SPDX-License-Identifier: Apache-2.0
// SHORT one-slot step adapter. Only launch transport is replaced.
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
alignas(64) thread_local uint32_t xs[32 + 4096 / 4];
thread_local uint32_t keysm[1], smw[1];
alignas(8) thread_local uint32_t selsm[1];
thread_local float sm[1];
unsigned launches;
template<class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const bool dot = launches == 0;
  if (launches++ >= 2 || strcmp(name, dot ? "k_dsa_dots" : "k_dsa_append") ||
      grid.x != (dot ? 3u : 4u) || grid.y != (dot ? 4u : 1u) || grid.z != 1 ||
      block.x != 256 || block.y != 1 || block.z != 1 || bytes != (dot ? 128u : 0u))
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

void test(SpkRt* rt, unsigned layout) {
  const size_t records = (layout == 2 ? 9 : 6) * 256;
  Buffer table(128, true), w(18*64*2, true), qn(128*2, true), kn(32*2, true);
  emu::weights(w.ptr(), 18*64*2);
  Buffer kv[] = {Buffer(records*336), Buffer(records*336)};
  Buffer ik[] = {Buffer(records*20), Buffer(records*20)};
  Buffer scratch(24*1536*4);
  SpkSlotView slot{};
  slot.capacity_tokens = 1536;
  slot.kv_layers = 2;
  for (unsigned l=0; l<2; ++l) {
    slot.kv_rows[l] = kv[l].ptr();
    slot.index_keys[l] = ik[l].ptr();
  }
  if (layout) slot.page_table = reinterpret_cast<const uint32_t*>(table.ptr());
  unsigned char saved[sizeof slot];
  memcpy(saved, &slot, sizeof slot);
  for (unsigned step=0; step<2; ++step) {
    SpkStepCtl ctl{};
    ctl.position = 766 + step;
    ctl.rows = 4;
    unsigned char control[sizeof ctl];
    memcpy(control, &ctl, sizeof ctl);
    for (unsigned layer=0; layer<2; ++layer) {
      Buffer qkv(4*800*2, true), x(4*64*2, true), head(4*2*4), ln(4*64*2);
      SpkDsaIndexArgs a{};
      a.ctl = &ctl; a.slot = &slot; a.from_ctl = 1; a.ops = SPK_DSA_APPEND;
      a.qkv = qkv.ptr(); a.x = x.ptr(); a.q_norm = qn.ptr(); a.k_norm = kn.ptr();
      a.wk_wp.dev = w.ptr(); a.wk_wp.format = SPK_FMT_RAW_BF16;
      a.wk_wp.n = 18; a.wk_wp.k = 64; a.wk_wp.bytes = 18*64*2;
      a.rows = 4; a.kv_layer = layer; a.topk = 300; a.row_sel = SPK_ROWS_ALL;
      a.q_heads = 3; a.head_dim = 160; a.idx_heads = 2; a.idx_dim = 16;
      a.scores = scratch.ptr(); a.scores_rows = 24; a.scores_stride = 1536;
      a.head_w = head.ptr(); a.x_ln = ln.ptr();
      launches = 0;
      if (!layout && !step && !layer) {
        auto bad = a;
        bad.scores_stride = 17; bad.scores_rows = 1;
        if (spk_k_dsa_index(rt, &bad) != SPK_E_INVALID || launches ||
            !strstr(rt->err, "needs the scores scratch")) emu::stop("17-float scratch accepted");
        rt->err[0] = 0;
        bad = a; bad.wk_wp.k = 63;
        if (spk_k_dsa_index(rt, &bad) != SPK_E_UNSUPPORTED || launches ||
            !strstr(rt->err, "not a multiple of 64")) emu::stop("63-column projection accepted");
        rt->err[0] = 0;
        for (auto* b : {&head,&ln,&scratch,&kv[0],&kv[1],&ik[0],&ik[1]}) b->check();
      }
      if (spk_k_dsa_index(rt, &a) != SPK_OK || launches != 2) emu::stop("append failed");
      for (auto* b : {&qkv,&x,&table,&w,&qn,&kn}) b->check();
      if (memcmp(saved,&slot,sizeof slot) || memcmp(control,&ctl,sizeof ctl)) emu::stop("record changed");
      for (auto* b : {&kv[0],&ik[0],&kv[1],&ik[1],&head,&ln,&scratch}) b->emit();
    }
  }
}
}
int main() {
  emu::require_build();
  emu::shared_region(xs, sizeof xs);
  SpkRt* rt = emu::runtime(20);
  emu::B.rng = 11;
  for (unsigned layout=0; layout<3; ++layout) test(rt,layout);
  if (getchar() != EOF) emu::stop("extra input");
}
