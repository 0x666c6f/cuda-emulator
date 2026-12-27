// SPDX-License-Identifier: Apache-2.0
// Sparkplug's unchanged k09_decode.cu on the CPU: cases on stdin, what each one left in memory on stdout. It computes and
// judges nothing: check.py has the inputs, the expected results and the format.
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#include "cuda_emu.h"
#include "launch_ex.h"
#include "fsub_rn.h"
#define __align__(n) __attribute__((aligned(n)))

namespace {
alignas(128) thread_local uint8_t sm[101376 + 4096];  // the kernel's extern __shared__ array: its limit and the guard
}
#include "k09_decode.cu"

#include <string>
#include <vector>

namespace {

const size_t kGuard = 64;

void get(void* to, size_t n) {
  if (fread(to, 1, n, stdin) != n) { fputs("the input ends early\n", stderr); exit(3); }
}
uint32_t word() { uint32_t v; get(&v, 4); return v; }
void put(const void* from, size_t n) { fwrite(from, 1, n, stdout); }
void put(uint32_t v) { put(&v, 4); }

// Bytes between two guards, `skew` bytes off a 64-byte boundary.
struct Buffer {
  std::vector<uint8_t> all, before;
  uint8_t* at;
  size_t size;
  Buffer(const void* from, size_t n, size_t skew = 0) : all(n + 3 * kGuard + skew, 0xA5), size(n) {
    at = all.data() + kGuard;
    at += (64 - (uintptr_t)at % 64) % 64 + skew;
    memcpy(at, from, n);
    before = all;
  }
  Buffer(Buffer&&) = default;
  bool guarded() const {  // everything but the bytes themselves
    const size_t lo = at - all.data();
    return !memcmp(all.data(), before.data(), lo) && !memcmp(at + size, before.data() + lo + size, all.size() - lo - size);
  }
  bool same() const { return all == before; }
};

Buffer read(size_t skew = 0) {
  std::vector<uint8_t> v(word());
  get(v.data(), v.size());
  return Buffer(v.data(), v.size(), skew);
}
void write(const Buffer& b) { put((uint32_t)b.size); put(b.at, b.size); }

enum { U, X, OUT, DECAY_BETA, CONV, DECAY_PARAMS, O_NORM, RECORDS, BUFFERS };

void one() {
  SpkGdpDecodeArgs a = {};
  a.heads = word(); a.key_dim = word(); a.value_dim = word(); a.householder = word(); a.d_model = word();
  a.rows = word(); a.entry_rows = word(); a.flags = word(); a.ring_offset = word();
  const uint32_t room = word(), seed = word(), null = word(), skewed = word(), skew = word(), entries = word();
  std::vector<Buffer> b, ring;
  for (uint32_t i = 0; i < BUFFERS; i++) b.push_back(read(i == skewed ? skew : 0));
  std::vector<SpkStepCtl> ctls(entries);
  std::vector<SpkSlotView> slots(entries);
  for (uint32_t e = 0; e < entries; e++) {
    memset(&ctls[e], 0x5A, sizeof ctls[e]);
    memset(&slots[e], 0x5A, sizeof slots[e]);
    ctls[e].position = word(); ctls[e].ring_base = word(); ctls[e].commit_row = word(); ctls[e].flags_out = 0;
    slots[e].ring_entries = word(); slots[e].recurrent_bytes = word();
    ring.push_back(read());
    slots[e].ring = ring[e].at;
  }
  Buffer ctl(ctls.data(), entries * sizeof(SpkStepCtl)), slot(slots.data(), entries * sizeof(SpkSlotView));
  auto at = [&](uint32_t i) -> uint8_t* { return i == null ? nullptr : b[i].at; };
  a.u = at(U); a.x = at(X); a.out = at(OUT); a.decay_beta = at(DECAY_BETA); a.conv = at(CONV);
  a.decay_params = at(DECAY_PARAMS); a.o_norm_weight = at(O_NORM); a.records = at(RECORDS);
  a.ctl = (SpkStepCtl*)ctl.at; a.slot = (SpkSlotView*)slot.at;

  static char stream;
  static SpkRt* rt = emu::runtime(20);
  rt->pdl = 1; rt->lane = 0; rt->room = room; rt->stream = (cudaStream_t)&stream; rt->err[0] = 0;
  emu::B.rng = seed;
  const SpkStatus status = spk_k_gdp_decode(rt, &a);

  std::vector<uint32_t> flags(entries);
  bool kept = slot.same() && ctl.guarded();
  for (uint32_t e = 0; e < entries; e++) {
    uint32_t& out = ((SpkStepCtl*)ctl.at)[e].flags_out;
    flags[e] = out;
    out = 0;
    kept = kept && ring[e].guarded();
  }
  kept = kept && ctl.same();
  for (uint32_t i = 0; i < BUFFERS; i++) kept = kept && (i == OUT || i == RECORDS ? b[i].guarded() : b[i].same());
  put((uint32_t)status); put((uint32_t)rt->room); put(kept);
  const std::string said = rt->err;
  put((uint32_t)said.size()); put(said.data(), said.size());
  for (uint32_t f : flags) put(f);
  write(b[OUT]); write(b[RECORDS]);
  for (const Buffer& r : ring) write(r);
}

}  // namespace

int main() {
  emu::shared_region(sm, sizeof sm);
  for (uint32_t n = word(); n > 0; n--) one();
  return 0;
}
