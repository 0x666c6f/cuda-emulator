// SPDX-License-Identifier: Apache-2.0
// Sparkplug's unchanged k10_prefill.cu on the CPU: cases on stdin, the kernels each one launched and what it left in memory
// on stdout. It computes and judges nothing: check.py has the inputs, the expected results and the format.
#ifdef CHECK_PREFETCH_L2
#include "prefetch_l2.h"
#include "ptx_traps.h"
// Keep trapping plain asm, but report the exact statement from common.cuh.
#undef asm
#define asm(...) emu::stop("PTX " #__VA_ARGS__)
namespace {
emu::PrefetchRange u_range, record_range;
}
#endif
#include "cuda_emu.h"
#include "fsub_rn.h"
#define __align__(n) __attribute__((aligned(n)))
// Two things the core lacks and K10 names, both without a choice: the number of set bits, and four floats as a value.
#define __popcll(x) __builtin_popcountll(x)
#define make_float4(x, y, z, w) (float4{(x), (y), (z), (w)})

#include <string>
#include <vector>

namespace {
alignas(128) thread_local float sm[(101376 + 4096) / 4];  // the kernels' extern __shared__ array: its limit and the guard
std::string route;                                        // the names of the kernels launched, in order
}
#undef spk_launch
#define spk_launch(rt, kernel, ...) (route += #kernel " ", emu::launch(rt, kernel, __VA_ARGS__))
#include "k10_prefill.cu"

namespace {

const size_t kGuard = 64;

void get(void* to, size_t n) {
  if (fread(to, 1, n, stdin) != n) { fputs("the input ends early\n", stderr); exit(3); }
}
uint32_t word() { uint32_t v; get(&v, 4); return v; }
void put(const void* from, size_t n) { fwrite(from, 1, n, stdout); }
void put(uint32_t v) { put(&v, 4); }
void put(const std::string& s) { put((uint32_t)s.size()); put(s.data(), s.size()); }

// The next buffer of the input: its offset from a 64-byte boundary, its size, its bytes. A guard lies on each side.
struct Buffer {
  std::vector<uint8_t> all, before;
  uint8_t* at;
  size_t size;
  Buffer() {
    const size_t skew = word();
    size = word();
    all.assign(size + 3 * kGuard + skew, 0xA5);
    at = all.data() + kGuard;
    at += (64 - (uintptr_t)at % 64) % 64 + skew;
    get(at, size);
    before = all;
  }
  Buffer(Buffer&&) = default;
  bool guarded() const {  // everything but the bytes themselves
    const size_t lo = at - all.data();
    return !memcmp(all.data(), before.data(), lo) && !memcmp(at + size, before.data() + lo + size, all.size() - lo - size);
  }
  bool same() const { return all == before; }
};

enum { U, X, DECAY_BETA, CONV, DECAY_PARAMS, O_NORM, BITMAP, OUT, RECORDS, RING, CHECKPOINTS, BUFFERS, SLOT = BUFFERS };

void one() {
  SpkGdpPrefillArgs a = {};
  a.heads = word(); a.key_dim = word(); a.value_dim = word(); a.householder = word(); a.d_model = word(); a.rows = word();
  a.ring_offset = word(); a.start_position = word(); a.ring_in = word(); a.ring_out = word();
  SpkSlotView slot;
  memset(&slot, 0x5A, sizeof slot);  // K10 reads three fields
  slot.ring_entries = word(); slot.recurrent_bytes = word();
  const uint32_t null = word(), seed = word();  // null: a bit for each buffer to leave out
  std::vector<Buffer> b;
  b.reserve(BUFFERS);
  for (uint32_t i = 0; i < BUFFERS; i++) b.emplace_back();
  slot.ring = b[RING].at;
  const SpkSlotView before = slot;
  auto at = [&](uint32_t i) -> void* { return null >> i & 1u ? nullptr : i == SLOT ? (void*)&slot : b[i].at; };
  a.u = at(U); a.x = at(X); a.out = at(OUT); a.records = at(RECORDS); a.decay_beta = at(DECAY_BETA); a.conv = at(CONV);
  a.decay_params = at(DECAY_PARAMS); a.o_norm_weight = at(O_NORM); a.slot = (SpkSlotView*)at(SLOT);
  a.checkpoint_bitmap = (uint64_t*)at(BITMAP); a.checkpoint_out = at(CHECKPOINTS);

  static char stream;
  static SpkRt* rt = emu::runtime(20);
  rt->stream = (cudaStream_t)&stream; rt->err[0] = 0;
  emu::B.rng = seed;
  route.clear();
#ifdef CHECK_PREFETCH_L2
  u_range = {b[U].at, b[U].size};
  record_range = {b[RECORDS].at, b[RECORDS].size};
  if (getenv("K10_TEST_EMPTY_RANGES")) u_range.bytes = record_range.bytes = 0;
#endif
  const SpkStatus status = spk_k_gdp_prefill(rt, &a);

  bool kept = !memcmp(&slot, &before, sizeof slot);
  for (uint32_t i = 0; i < BUFFERS; i++) kept = kept && (i < OUT ? b[i].same() : b[i].guarded());
  put((uint32_t)status); put((uint32_t)kept); put(std::string(rt->err)); put(route);
  for (uint32_t i = OUT; i < BUFFERS; i++) put(std::string((const char*)b[i].at, b[i].size));
}

}  // namespace

int main() {
  emu::shared_region((uint8_t*)sm, sizeof sm);
  for (uint32_t n = word(); n > 0; n--) one();
  return 0;
}
