// SPDX-License-Identifier: Apache-2.0
// Calls Sparkplug's unchanged spk_k_dsa_index with SPK_DSA_TOPK on what check.py sends, and writes back the launches, the scores
// after every group of rows and the selections. It judges nothing but its guards.
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_CLZ
#define SPARKPLUG_EMU_K11_FMAXF
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#include "tensor_inputs.h"
#include <sys/mman.h>
#include <unistd.h>
#include <string>
#include <vector>

#define __align__(n) __attribute__((aligned(n)))

namespace {

constexpr size_t kRegion = 101376 + 4096;  // a block's limit and the emulator's guard behind it
alignas(128) thread_local uint32_t keysm[kRegion / 4];
thread_local uint32_t xs[1], smw[1];  // of kernels that are not launched
thread_local float sm[1];

constexpr bool same(const char* a, const char* b) {
  while (*a && *a == *b) a++, b++;
  return *a == *b;
}
template <bool known> void ptx() { static_assert(known, "another PTX text than the one this check has"); }

// 0: a NaN code stops, as in the emulator. Else the FP16 bits a NaN code becomes. Test-local: NVIDIA's text says that 0x7f and
// 0xff are NaNs and not which NaN the conversion gives.
uint32_t nan_half = 0;
uint32_t convert(uint32_t codes) {
  if (!nan_half) return emu::tensor_inputs::e4m3x2_to_f16x2(codes);
  uint32_t out = 0;
  for (int i = 0; i < 2; i++) {
    const uint32_t c = codes >> (8 * i) & 255u;
    out |= ((c & 127u) == 127u ? nan_half : emu::tensor_inputs::e4m3x2_to_f16x2(c) & 0xFFFFu) << (16 * i);
  }
  return out;
}

struct Launch { std::string kernel; uint32_t blocks, threads, smem; };
std::vector<Launch> launches;
std::vector<uint32_t> snapshots;
const uint32_t* scores_at;
size_t scores_words;

template <class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  // The launcher's `scan` is a pointer to k_dsa_scan<R>.
  static const char* const known[] = {"k_dsa_scan_rows", "k_dsa_scan_step", "scan", "k_dsa_select", "k_dsa_select_step"};
  int i = 0;
  while (i < 5 && !same(name, known[i])) i++;
  if (i == 5) emu::stop("K11 scan fixture: a launch of another kernel");
  launches.push_back({name, grid.x * grid.y * grid.z, block.x * block.y * block.z, (uint32_t)smem});
  emu::shared_region(keysm, sizeof keysm);
  emu::run_grid(grid, block, smem, [&] { kernel(args...); });
  if (i >= 3) snapshots.insert(snapshots.end(), scores_at, scores_at + scores_words);  // the group is finished
}

}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#define selsm keysm /* one region for the kernels, as a block has */
#undef asm
#define PTX_AT(line) PTX_##line
#define PTX_ON(line) PTX_AT(line)
#define asm(...) PTX_ON(__LINE__)(#__VA_ARGS__)
#define PTX_442(text) (ptx<same(text, "\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h) : \"h\"((uint16_t)codes)")>(), h = convert(codes & 0xFFFFu))
#define PTX_1383(text) emu::no_instruction() /* K12's */
#define PTX_1386(text) emu::no_instruction()
#include "k11_dsa.cu"
#undef asm

namespace {

const size_t kGuard = 4096;

void get(void* to, size_t n) {
  if (n && fread(to, 1, n, stdin) != n) emu::stop("K11 scan fixture: short input");
}
uint32_t word() { uint32_t v; get(&v, 4); return v; }
void put(const void* from, size_t n) {
  if (n && fwrite(from, 1, n, stdout) != n) emu::stop("K11 scan fixture: short output");
}
void put(uint32_t v) { put(&v, 4); }

// Bytes at a 128-byte boundary between two guards.
struct Buffer {
  std::vector<uint8_t> all;
  size_t lo, size;
  Buffer(size_t n) : all(n + 2 * kGuard + 128, 0xA5), size(n) { lo = kGuard + (128 - (uintptr_t)(all.data() + kGuard) % 128) % 128; }
  uint8_t* at() { return all.data() + lo; }
  bool guarded() const {
    for (size_t i = 0; i < all.size(); i++)
      if ((i < lo || i >= lo + size) && all[i] != 0xA5) return false;
    return true;
  }
};

// Read-only bytes at a 128-byte boundary. The page behind the last 128-byte line they touch is not there.
const uint8_t* fenced(size_t n) {
  const size_t page = (size_t)sysconf(_SC_PAGESIZE), lines = (n + 127) / 128 * 128, body = (lines + page - 1) / page * page;
  uint8_t* m = (uint8_t*)mmap(nullptr, body + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) emu::stop("K11 scan fixture: no memory");
  uint8_t* at = m + body - lines;
  memset(m, 0x7F, body);  // a NaN code, which stops where it is decoded
  get(at, n);
  if (mprotect(m, body, PROT_READ) || mprotect(m + body, page, PROT_NONE)) emu::stop("K11 scan fixture: no page protection");
  return at;
}

}  // namespace

int main() {
  emu::require_build();
  const uint32_t sms = word(), seed = word(), pass = word(), start = word(), rows = word(), group = word();
  const uint32_t topk = word(), capacity = word(), stride = word();
  nan_half = word();
  const uint8_t* keys = fenced((size_t)capacity * 132);
  const uint8_t* q = fenced((size_t)rows * 4 * 128 * 2);
  const uint8_t* w = fenced((size_t)rows * 4 * 4);
  if (getchar() != EOF) emu::stop("K11 scan fixture: input left over");
  Buffer scores((size_t)group * stride * 4), sel((size_t)rows * topk * 4);
  for (size_t i = 0; i < scores.size; i += 4) { const uint32_t v = 0x7FC01234u; memcpy(scores.at() + i, &v, 4); }
  for (size_t i = 0; i < sel.size; i += 4) { const int32_t v = pass ? -2 : -3; memcpy(sel.at() + i, &v, 4); }
  scores_at = (const uint32_t*)scores.at();
  scores_words = scores.size / 4;

  SpkSlotView slot = {};
  slot.capacity_tokens = capacity;
  slot.kv_layers = 1;
  slot.index_keys[0] = (void*)keys;
  SpkStepCtl ctl = {};
  ctl.position = start;
  const SpkSlotView slot0 = slot;
  const SpkStepCtl ctl0 = ctl;
  SpkDsaIndexArgs a = {};
  a.q_idx = q;
  a.head_w = (void*)w;
  a.sel = sel.at();
  a.scores = scores.at();
  a.scores_stride = stride;
  a.scores_rows = group;
  a.ctl = &ctl;
  a.slot = &slot;
  a.start_position = pass ? start : 0;
  a.from_ctl = pass ? 0 : 1;
  a.ops = SPK_DSA_TOPK;
  a.rows = rows;
  a.topk = topk;
  a.row_sel = SPK_ROWS_ALL;
  a.q_heads = 16;
  a.head_dim = 256;
  a.idx_heads = 4;
  a.idx_dim = 128;
  SpkRt* rt = emu::runtime((int)sms);
  emu::B.rng = seed;
  const SpkStatus status = spk_k_dsa_index(rt, &a);

  put((uint32_t)status);
  put((uint32_t)(scores.guarded() && sel.guarded() && !memcmp(&slot, &slot0, sizeof slot) && !memcmp(&ctl, &ctl0, sizeof ctl)));
  put((uint32_t)launches.size());
  for (const Launch& l : launches) {
    put((uint32_t)l.kernel.size());
    put(l.kernel.data(), l.kernel.size());
    put(l.blocks); put(l.threads); put(l.smem);
  }
  put(sel.at(), sel.size);
  put((uint32_t)(snapshots.size() / scores_words));
  put(snapshots.data(), snapshots.size() * 4);
}
