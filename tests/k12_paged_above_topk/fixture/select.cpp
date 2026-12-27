// SPDX-License-Identifier: Apache-2.0
// SHORT K11 selection. Exact finite pair conversion at the pinned PTX site.
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_CLZ
#define SPARKPLUG_EMU_K11_FMAXF
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#include "tensor_inputs.h"
#include <cstring>
#include <vector>
#define __align__(n) __attribute__((aligned(n)))

namespace {
alignas(128) thread_local uint32_t keysm[(5664 + 4096) / 4];
thread_local uint32_t xs[1], smw[1];
alignas(8) thread_local uint32_t selsm[1];
thread_local float sm[1];
unsigned launches;
template<class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  const bool scan = launches == 0;
  if (launches++ >= 2 || strcmp(name, scan ? "scan" : "k_dsa_select") ||
      grid.x != (scan ? 40u : 4u) || grid.y != 1 || grid.z != 1 ||
      block.x != (scan ? 256u : 512u) || block.y != 1 || block.z != 1 ||
      bytes != (scan ? 5664u : 0u)) emu::stop("unexpected launch");
  emu::run_grid(grid, block, bytes, [&] { kernel(args...); });
}
}
#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#undef asm
#define PTX_AT(n) PTX_##n
#define PTX_ON(n) PTX_AT(n)
#define asm(...) PTX_ON(__LINE__)()
#define PTX_442() h = emu::tensor_inputs::e4m3x2_to_f16x2(codes)
#define PTX_1383() emu::no_instruction()
#define PTX_1386() emu::no_instruction()
#include "k11_dsa.cu"
#undef asm

namespace {
struct Buf {
  std::vector<unsigned char> data, before;
  unsigned char* ptr() { return data.data()+128; }
  Buf(unsigned size, bool input) : data(size+256, 0xa5) {
    if (input && fread(ptr(), 1, size, stdin) != size) emu::stop("input");
    before = data;
  }
  void check() const { if (data != before) emu::stop("input changed"); }
  void emit() const {
    if (fwrite(data.data(), 1, data.size(), stdout) != data.size()) emu::stop("short write");
  }
};
}
int main() {
  emu::require_build();
  emu::shared_region(keysm, sizeof keysm);
  auto rt = emu::runtime(20);
  emu::B.rng = 133;
  for (int layout=0; layout<3; ++layout) {
    Buf query(256,true), heads(32,true), table(128,true), keys(9*256*20,true);
    Buf scores(24*1536*4,false), selected(4*300*4,false);
    SpkSlotView view{};
    view.capacity_tokens = 1536;
    view.kv_layers = 2;
    view.index_keys[0] = keys.ptr();
    if (layout) view.page_table = reinterpret_cast<const uint32_t*>(table.ptr());
    unsigned char copy[sizeof view];
    memcpy(copy,&view,sizeof view);
    SpkDsaIndexArgs a{};
    a.slot = &view; a.ops = SPK_DSA_TOPK;
    a.q_idx = query.ptr(); a.head_w = heads.ptr(); a.sel = selected.ptr();
    a.rows = 4; a.start_position = 300; a.topk = 300;
    a.q_heads = 3; a.head_dim = 160; a.idx_heads = 2; a.idx_dim = 16;
    a.scores_stride = 1536; a.scores_rows = 24; a.scores = scores.ptr();
    launches = 0;
    auto refuse = [&](SpkDsaIndexArgs bad, const char* message) {
      if (spk_k_dsa_index(rt,&bad) != SPK_E_INVALID || launches || !strstr(rt->err,message))
        emu::stop("missing refusal");
      rt->err[0] = 0;
      selected.check(); scores.check();
    };
    auto bad = a; bad.q_idx = nullptr;
    refuse(bad,"top-k: null buffer");
    bad = a; bad.scores_rows = 0;
    refuse(bad,"top-k needs the scores scratch");
    if (spk_k_dsa_index(rt,&a) != SPK_OK || launches != 2) emu::stop("selection failed");
    for (auto* b : {&table,&heads,&keys,&query}) b->check();
    if (memcmp(&view,copy,sizeof view)) emu::stop("view");
    scores.emit(); selected.emit();
  }
  if (getchar()!=EOF || ferror(stdin) || fflush(stdout)) emu::stop("stream");
}
