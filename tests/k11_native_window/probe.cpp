// SPDX-License-Identifier: Apache-2.0
// The launches of Sparkplug's the_native_window_reaches_the_last_row_through_a_shuffled_table on its unchanged k11_dsa.cu. What they
// left in memory goes to stdout, without loss: arrays that are nearly all fill go as their other records, scores as runs. It judges nothing.
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_CLZ
#define SPARKPLUG_EMU_K11_FMAXF
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#include "mma_exact.h"
#include "tensor_inputs.h"
#include <sys/mman.h>
#include <string>
#include <vector>
#define __align__(n) __attribute__((aligned(n)))

namespace {

constexpr size_t kRegion = 101376 + 4096;  // a block's limit and the emulator's guard behind it
alignas(128) thread_local uint32_t keysm[kRegion / 4];
alignas(128) thread_local float sm[kRegion / 4];

constexpr bool same(const char* a, const char* b) {
  while (*a && *a == *b) a++, b++;
  return *a == *b;
}
template <bool KNOWN> void ptx() { static_assert(KNOWN, "PTX that this wrapper does not know"); }

struct { const uint8_t* at; size_t size; } kv_rows;
uint4 gather(const void* p, uint64_t) { return emu::tensor_inputs::gather16(kv_rows.at, kv_rows.size, p); }
template <int MODE> uint64_t no_policy() { return 0; }  // nothing here has an L2

struct Launch { std::string kernel; uint32_t x, y, threads, smem; };
std::vector<Launch> launches;
template <class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  static const char* const known[] = {"k_dsa_dots", "k_dsa_dots_rows", "k_dsa_append", "k_dsa_scan_step", "k_dsa_select_step",
                                      "k_dsa_scan_rows", "k_dsa_select", "k_smqa_tc", "k_smqa_merge"};
  bool ok = grid.z == 1;
  int i = 0;
  while (i < 9 && !same(name, known[i])) i++;
  if (!ok || i == 9) emu::stop("a launch of another kernel");
  launches.push_back({name, grid.x, grid.y, block.x, (uint32_t)smem});
  emu::shared_region(i == 8 ? (void*)sm : (void*)keysm, kRegion);
  emu::run_grid(grid, block, smem, [&] { kernel(args...); });
}

}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#define spk_ld_gather16 gather
#define spk_l2_policy no_policy
#define xs keysm /* one region for the kernels, as a block has */
#define selsm keysm
#define smw keysm
#undef asm
#undef volatile
#define PTX_AT(line) PTX_##line
#define PTX_ON(line) PTX_AT(line)
#define asm(...) PTX_ON(__LINE__)(#__VA_ARGS__)
#define PTX_442(text) (ptx<same(text, "\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h) : \"h\"((uint16_t)codes)")>(), h = emu::tensor_inputs::e4m3x2_to_f16x2(codes & 0xFFFFu))
#define PTX_1383(text) PTX_442(text)
#define PTX_1386(text) (ptx<same(text, "\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo)")>(), r = emu::pack_bfloat_pair(lo, hi))
#define volatile(...)                                                                                        \
  ("" : : "r"((ptx<same(#__VA_ARGS__,                                                                        \
    "\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "          \
    "{%0,%1,%2,%3};\\n\" : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3]) : \"r\"(a[0]), "           \
    "\"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1)")>(),                                       \
    emu::mma_exact::mma_bf16_acc(c, a, b0, b1), 0)))
#include "k11_dsa.cu"
#undef asm
#undef volatile

namespace {

constexpr uint32_t H = 16, HD = 256, IH = 4, ID = 128, TOPK = 2048, D = 3072, PAGE = 256, PAGES = 4096, GROUP = 32, ROWS = GROUP + 1;
constexpr uint32_t CAPACITY = PAGES * PAGE, KVB = 2 * HD + 16, IKB = ID + 4, QKV = (H + 2) * HD * 2, ATTN = H * HD * 2;

void get(void* to, size_t n) { if (fread(to, 1, n, stdin) != n) emu::stop("short input"); }
void put(const void* from, size_t n) { if (n && fwrite(from, 1, n, stdout) != n) emu::stop("short output"); }
void put(uint32_t v) { put(&v, 4); }

// Bytes that end at a page which is not there, and begin behind one. What is left of the first page is checked.
struct Array {
  uint8_t *pages, *at;
  size_t body, size;
  Array(size_t n, int fill, bool input = false) : size(n) {
    body = (n + 4095) / 4096 * 4096;
    pages = (uint8_t*)mmap(nullptr, body + 8192, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (pages == MAP_FAILED || mprotect(pages + 4096, body, PROT_READ | PROT_WRITE)) emu::stop("no memory");
    memset(pages + 4096, 0x5A, body - n);
    at = pages + 4096 + body - n;
    if ((uintptr_t)at % 16) emu::stop("an array off its boundary");
    memset(at, fill, n);
    if (input) {
      get(at, n);
      if (mprotect(pages + 4096, body, PROT_READ)) emu::stop("no protection");
    }
  }
  bool kept() const {
    for (const uint8_t* p = pages + 4096; p < at; p++) if (*p != 0x5A) return false;
    return true;
  }
  void all() const { put((uint32_t)size); put(at, size); }
  void records(size_t width) const {  // those that are not all 0xA5
    std::vector<uint8_t> none(width, 0xA5);
    std::vector<uint32_t> some;
    for (size_t i = 0; i < size / width; i++) if (memcmp(at + i * width, none.data(), width)) some.push_back((uint32_t)i);
    put((uint32_t)some.size());
    for (uint32_t i : some) { put(i); put(at + i * width, width); }
  }
  void runs() const {
    const uint32_t* v = (const uint32_t*)at;
    std::vector<uint32_t> out;
    for (size_t i = 0, j; i < size / 4; i = j) {
      for (j = i + 1; j < size / 4 && v[j] == v[i]; j++) {}
      out.push_back(v[i]);
      out.push_back((uint32_t)(j - i));
    }
    put((uint32_t)out.size() / 2);
    put(out.data(), out.size() * 4);
  }
};

}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  const int sms = argc == 2 ? atoi(argv[1]) : 0;  // of the runtime: the two scans and the split K12 size their launches by it
  if (sms != 20 && sms != 48) emu::stop("a number of SMs without an expected list of launches");
  uint32_t head[2];  // pages of the arrays, seed of the thread schedule
  get(head, sizeof head);
  const bool tabled = head[0] != PAGES;
  Array qkv(ROWS * QKV, 0, true), x(ROWS * D * 2, 0, true), q_idx(ROWS * IH * ID * 2, 0, true), wkp((ID + IH) * D * 2, 0, true);
  Array q_norm(4 * D, 0, true), k_norm(4 * ID, 0, true), table(PAGES * 4, 0, true);
  if (getchar() != EOF) emu::stop("input left over");
  Array kv((size_t)head[0] * PAGE * KVB, 0xA5), keys((size_t)head[0] * PAGE * IKB, 0xA5), scores((size_t)GROUP * CAPACITY * 4, 0);
  Array head_w(ROWS * IH * 4, 0), x_ln(ROWS * D * 2, 0), sel(ROWS * TOPK * 4, 0), attn(ROWS * ATTN, 0), split(ROWS * ATTN, 0);
  const uint32_t parts_floats = 24 * smqa_row_floats(H, HD, TOPK / 32);  // smqa_parts_floats(24, 64, 16, 256)
  Array parts((size_t)parts_floats * 4, 0);
  emu::weights(wkp.at, wkp.size);
  kv_rows = {kv.at, kv.size};

  SpkSlotView slot[2] = {};  // the slot's record, and a step program's copy of it
  slot[0].capacity_tokens = CAPACITY;
  slot[0].kv_layers = 1;
  slot[0].kv_rows[0] = kv.at;
  slot[0].index_keys[0] = keys.at;
  slot[0].page_table = tabled ? (const uint32_t*)table.at : nullptr;
  slot[1] = slot[0];
  SpkStepCtl ctl = {};
  ctl.position = CAPACITY - 1;
  ctl.rows = 1;
  SpkSlotView slot0[2];
  SpkStepCtl ctl0;
  memcpy(slot0, slot, sizeof slot);
  memcpy(&ctl0, &ctl, sizeof ctl);

  SpkRt* rt = emu::runtime(sms);
  emu::B.rng = head[1];
  auto done = [&](SpkStatus s) { if (s != SPK_OK) emu::stop(rt->err); };
  auto index = [&](uint32_t first, uint32_t n, bool step, uint64_t position, uint32_t ops) {
    SpkDsaIndexArgs a = {};
    a.qkv = qkv.at + first * QKV; a.x = x.at + first * D * 2; a.q_idx = q_idx.at + first * IH * ID * 2;
    a.wk_wp.dev = wkp.at; a.wk_wp.bytes = wkp.size; a.wk_wp.format = SPK_FMT_RAW_BF16; a.wk_wp.n = ID + IH; a.wk_wp.k = D;
    a.q_norm = q_norm.at; a.k_norm = k_norm.at;
    a.head_w = head_w.at + first * IH * 4; a.x_ln = x_ln.at + first * D * 2; a.sel = sel.at + first * TOPK * 4;
    a.rows = n; a.topk = TOPK; a.row_sel = SPK_ROWS_ALL; a.q_heads = H; a.head_dim = HD; a.idx_heads = IH; a.idx_dim = ID;
    a.scores = scores.at; a.scores_stride = CAPACITY; a.scores_rows = GROUP;
    a.slot = &slot[step]; a.ctl = step ? &ctl : nullptr; a.from_ctl = step; a.start_position = position; a.ops = ops;
    done(spk_k_dsa_index(rt, &a));
  };
  auto attend = [&](uint32_t r, bool step) {
    SpkSmqaArgs a = {};
    a.qkv = qkv.at + r * QKV; a.sel = sel.at + r * TOPK * 4; a.out = attn.at + r * ATTN;
    a.ctl = step ? &ctl : nullptr; a.slot = &slot[step];
    a.rows = 1; a.heads = H; a.head_dim = HD; a.topk = TOPK; a.row_sel = SPK_ROWS_ALL;
    done(spk_k_smqa_attend(rt, &a));
    a.out = split.at + r * ATTN; a.parts = parts.at; a.parts_floats = parts_floats;
    done(spk_k_smqa_attend(rt, &a));
  };

  index(0, 1, true, 0, SPK_DSA_APPEND);  // a step at the last position
  index(0, 1, true, 0, SPK_DSA_TOPK);
  scores.runs();
  attend(0, true);
  index(1, GROUP, false, CAPACITY / 2 - 1, SPK_DSA_APPEND);  // a prefill pass over the middle
  index(1, GROUP, false, CAPACITY / 2 - 1, SPK_DSA_TOPK);
  scores.runs();
  attend(1, false);
  attend(2, false);

  bool kept = !memcmp(slot, slot0, sizeof slot) && !memcmp(&ctl, &ctl0, sizeof ctl);
  for (const Array* a : {&qkv, &x, &q_idx, &wkp, &q_norm, &k_norm, &table, &kv, &keys, &scores, &head_w, &x_ln, &sel, &attn, &split, &parts})
    kept = kept && a->kept();
  put((uint32_t)kept);
  put((uint32_t)launches.size());
  for (const Launch& l : launches) {
    put((uint32_t)l.kernel.size());
    put(l.kernel.data(), l.kernel.size());
    put(l.x); put(l.y); put(l.threads); put(l.smem);
  }
  kv.records(KVB);
  keys.records(IKB);
  for (const Array* a : {&head_w, &x_ln, &sel, &attn, &split}) a->all();
}
