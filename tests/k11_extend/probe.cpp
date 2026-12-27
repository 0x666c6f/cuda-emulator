// SPDX-License-Identifier: Apache-2.0
// Calls Sparkplug's unchanged spk_k_dsa_index on the wire images check.py makes and writes back what memory holds. It judges
// nothing but its guards and the inputs it was given.
#define SPARKPLUG_EMU_MAKE_UINT4      // the rest of the file has to compile; none of it is launched
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ENABLE_CLZ
#include "cuda_emu.h"
#include "api.h"
#include "fsub_rn.h"
#include "float_extrema.h"
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#define __align__(n) __attribute__((aligned(n)))

namespace {

using emu::extrema::fmaxf;  // warp_max and put_kv in the included kernel namespace

struct Launch { uint32_t blocks, threads; };
std::vector<Launch> launches;

template <class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (strcmp(name, "k_dsa_extend")) emu::stop("K11 extend fixture: a launch of another kernel");
  launches.push_back({grid.x * grid.y * grid.z, block.x * block.y * block.z});
  emu::run_grid(grid, block, smem, [&] { kernel(args...); });
}

// The extern __shared__ arrays of kernels that are not launched.
thread_local uint32_t xs[1], keysm[1], smw[1];
alignas(8) thread_local uint32_t selsm[1];
thread_local float sm[1];

}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#include "k11_dsa.cu"

namespace {

const size_t kGuard = 64;

void get(void* to, size_t n) {
  if (n && fread(to, 1, n, stdin) != n) emu::stop("K11 extend fixture: short input");
}
template <class T = uint32_t>
T word() { T v; get(&v, sizeof v); return v; }
void put(const void* from, size_t n) {
  if (n && fwrite(from, 1, n, stdout) != n) emu::stop("K11 extend fixture: short output");
}
void put(uint32_t v) { put(&v, 4); }

// Bytes at a 64-byte boundary, between two guards.
struct Buffer {
  std::vector<uint8_t> all, before;
  size_t lo, size;
  Buffer(const void* from, size_t n) : all(n + 3 * kGuard, 0xA5), size(n) {
    lo = kGuard + (64 - (uintptr_t)(all.data() + kGuard) % 64) % 64;
    if (n) memcpy(all.data() + lo, from, n);
    before = all;
  }
  uint8_t* at() { return all.data() + lo; }
  bool same() const { return all == before; }
  bool guarded() const {
    return !memcmp(all.data(), before.data(), lo) && !memcmp(&all[lo + size], &before[lo + size], all.size() - lo - size);
  }
};
using Held = std::unique_ptr<Buffer>;

Held read() {
  std::vector<uint8_t> v(word());
  get(v.data(), v.size());
  return Held(new Buffer(v.data(), v.size()));
}
void write(Buffer& b) { put((uint32_t)b.size); put(b.at(), b.size); }

enum { NO_RT = 1, NO_ARGS = 2, NO_QKV = 4, NO_FROM = 8, NO_SEL = 16, NO_CTL = 32, NO_SLOT = 64 };

void one(SpkRt* rt) {
  const uint32_t seed = word(), null = word();
  SpkDsaIndexArgs a = {};
  a.ops = word(); a.rows = word(); a.kv_layer = word(); a.topk = word(); a.from_ctl = word(); a.row_sel = word();
  a.q_heads = word(); a.head_dim = word(); a.idx_heads = word(); a.idx_dim = word(); a.entry_rows = word(); a.window = word();
  a.start_position = word<uint64_t>();
  Held qkv = read(), from = read(), sel = read();
  const uint32_t entries = word();
  std::vector<SpkStepCtl> ctls(entries);
  std::vector<SpkSlotView> slots(entries);
  memset((void*)ctls.data(), 0x5A, entries * sizeof(SpkStepCtl));  // whatever is not set below is no use to anybody
  memset((void*)slots.data(), 0x5A, entries * sizeof(SpkSlotView));
  std::vector<Held> tables, images;
  for (uint32_t e = 0; e < entries; e++) {
    ctls[e].position = word<uint64_t>();
    ctls[e].commit_row = word();
    slots[e].capacity_tokens = word<uint64_t>();
    slots[e].kv_layers = word();
    tables.push_back(read());
    slots[e].page_table = tables[e]->size ? (const uint32_t*)tables[e]->at() : nullptr;
    const uint64_t skipped = word<uint64_t>();  // bytes of KV rows in front of the image
    images.push_back(read());
    if (a.kv_layer < 16) slots[e].kv_rows[a.kv_layer] = (void*)((uintptr_t)images[e]->at() - skipped);
  }
  Buffer ctl(ctls.data(), entries * sizeof(SpkStepCtl)), slot(slots.data(), entries * sizeof(SpkSlotView));
  a.qkv = null & NO_QKV ? nullptr : qkv->at();
  a.x = null & NO_FROM ? nullptr : from->at();
  a.sel = null & NO_SEL ? nullptr : sel->at();
  a.ctl = null & NO_CTL ? nullptr : (SpkStepCtl*)ctl.at();
  a.slot = null & NO_SLOT ? nullptr : (SpkSlotView*)slot.at();
  // Something to point at for a call that asks for the top-k, which must not get further than its launch.
  float scratch[4] = {};
  a.q_idx = a.head_w = a.scores = scratch;
  a.scores_stride = 4;
  a.scores_rows = 1;

  launches.clear();
  rt->err[0] = 0;
  emu::B.rng = seed;
  const SpkStatus status = spk_k_dsa_index(null & NO_RT ? nullptr : rt, null & NO_ARGS ? nullptr : &a);
  bool kept = qkv->same() && from->same() && ctl.same() && slot.same() && sel->guarded();
  for (uint32_t e = 0; e < entries; e++) kept = kept && tables[e]->same() && images[e]->guarded();
  const std::string said = rt->err;
  put((uint32_t)status);
  put((uint32_t)kept);
  put((uint32_t)said.size());
  put(said.data(), said.size());
  put((uint32_t)launches.size());
  for (const Launch& l : launches) { put(l.blocks); put(l.threads); }
  write(*sel);
  for (Held& i : images) write(*i);
}

}  // namespace

int main() {
  emu::require_build();
  alignas(64) static uint8_t shared[4096];  // the grid asks for none; the emulator keeps its guard there
  emu::shared_region(shared, sizeof shared);
  SpkRt* rt = emu::runtime(20);
  for (uint32_t n = word(); n > 0; n--) one(rt);
  if (getchar() != EOF) emu::stop("K11 extend fixture: input left over");
}
