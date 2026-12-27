// SPDX-License-Identifier: Apache-2.0
// The unchanged k07_ring.cu on the CPU emulator, reached as a prefill pass reaches it: through spk_k_w25_prefill of the
// unchanged k06_experts.cu, with fewer rows of h than tokens. Compared with reference.cpp. Built and judged by check.py.
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <string>
#include <type_traits>

#include "launch_ex.h"

// What the rest of k06_experts.cu needs to compile and link. Kernels of other files are refused, never replaced.
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
namespace {
// The kernels' `extern __shared__` arrays. Only the reduction runs, on the second.
thread_local uint32_t smem[1];
alignas(128) thread_local float sum_s[2048];
struct RedP;

int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset: only the line kernels' queues get one"); }

#undef spk_launch
template <class... K, class... A>
void experts_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (!std::is_same_v<void(K...), void(RedP)>) emu::stop("a kernel of k06_experts.cu other than the reduction");
  emu::shared_region(sum_s, sizeof sum_s);
  spk_launch(rt, kernel, grid, block, bytes, args...);
}
#define spk_launch experts_launch
#define spk_launch_alone experts_launch
}  // namespace
#include K06_SOURCE

static SpkStatus elsewhere(SpkRt* rt, const char* what) { return spk_fail(rt, SPK_E_UNSUPPORTED, "not in this test: %s", what); }
bool spk_expert_batch_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_expert_batch(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k06_batch.cu"); }
SpkStatus spk_columns_w2(SpkRt* rt, const SpkExpertArgs*, bool, bool) { return elsewhere(rt, "k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_mxfp4_batch_w1(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k08_batch.cu"); }
bool spk_s2_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_s2_experts(SpkRt* rt, const SpkExpertArgs*, uint32_t) { return elsewhere(rt, "k08_s2.cu"); }

#include "../k06_line/reference.h"  // the reduction's, which is the same kernel
#include "reference.h"

namespace {
constexpr uint32_t kRecord = 1769472, kGuard = 64, kTopK = 32, kPlaces = 24, kRoutes = 96, kChunkRows = kPlaces * kRoutes / kTopK;
constexpr float kEps = 1e-5f;
constexpr uint64_t kMask = 0x8777788878887888ull;

struct Route {
  int32_t token, slot;
  float weight;
};
struct Group {
  int32_t expert, count;
  std::vector<std::pair<uint32_t, Route>> routes;  // by place in the group. The other entries name no token
};

struct Case {
  uint32_t rows, stored, stated;  // tokens, experts there are, experts the call states
  float clamp;
  uint64_t mask;
  std::vector<uint8_t> experts;
  std::vector<uint16_t> a, norm;
  std::vector<int32_t> groups;
  std::vector<uint16_t> h, out;  // expected. h is the ring as the last chunks leave it
  std::vector<bool> written;     // the ring's rows that a route wrote
  std::vector<float> y;
  Terms terms;
  Open reduced;
  uint8_t* dev() { return (uint8_t*)(((uintptr_t)experts.data() + 127) & ~(uintptr_t)127); }
};

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
uint16_t half(float v) { return emu::half_rn(v); }

// `size`: the number of groups as the record states it.
template <class S, class A>
Case make(uint32_t rows, uint32_t stored, uint32_t stated, float clamp, uint64_t mask, int32_t size, const std::vector<Group>& groups, S scale, A activation) {
  Case c = {};
  c.rows = rows, c.stored = stored, c.stated = stated, c.clamp = clamp, c.mask = mask;
  c.experts.resize((size_t)stored * kRecord + 128);
  for (uint32_t e = 0; e < stored; e++) {
    uint8_t* rec = c.dev() + (size_t)e * kRecord;
    for (uint32_t i = 0; i < kRecord; i += 8) {
      const uint64_t v = mix(((uint64_t)e << 32) + i);
      memcpy(rec + i, &v, 8);
    }
    for (uint32_t i = 0; i < 49152; i++) {
      const uint16_t s1 = half(scale(mix(i + 1000003u * e))), s2 = half(scale(mix(i + 1000003u * e + 500000u)));
      memcpy(rec + 786432 + 2 * i, &s1, 2);
      memcpy(rec + 1671168 + 2 * i, &s2, 2);
    }
  }
  for (uint32_t t = 0; t < rows; t++)
    for (uint32_t i = 0; i < 768; i++) c.a.push_back(half(activation(t, i)));
  for (uint32_t i = 0; i < 768; i++) c.norm.push_back((uint16_t)(0x3F00 + mix(i) % 256));  // BF16, 0.5 to 2

  // The Groups record, spk_groups_view's: size | expert[limit] | count[limit] | token[slots] | slot[slots] | weight[slots].
  const uint32_t all = rows * kTopK, limit = stated + (all + 15) / 16, slots = 32 * stated + all;
  c.groups.assign(1 + 2 * limit + 3 * (size_t)slots, -1);
  c.groups[0] = size;
  c.h.assign((size_t)kPlaces * kRoutes * 4096, 0);
  c.written.assign(kPlaces * kRoutes, false);
  c.y.assign((size_t)all * 768, 0.0f);
  c.out.assign((size_t)rows * 768, 0);
  std::vector<bool> routed(all);
  uint32_t entries = 0, chunks = 0;
  const uint32_t read = std::min((uint32_t)std::max(size, 0), std::min(stated, all));
  for (uint32_t g = 0; g < groups.size(); g++) {
    c.groups[1 + g] = groups[g].expert;
    c.groups[1 + limit + g] = groups[g].count;
    const uint32_t count = std::min((uint32_t)std::max(groups[g].count, 0), slots - entries);
    for (const auto& [j, r] : groups[g].routes) {
      const uint32_t at = 1 + 2 * limit + entries + j;
      c.groups[at] = r.token, c.groups[at + slots] = r.slot, c.groups[at + 2 * slots] = emu::bits<int32_t>(r.weight);
      if (g >= read || j >= count || (uint32_t)groups[g].expert >= stated || (uint32_t)r.token >= rows || (uint32_t)r.slot >= kTopK) continue;
      const uint32_t s = r.token * kTopK + r.slot, place = (chunks + j / kRoutes) % kPlaces * kRoutes + j % kRoutes;
      if (routed[s]) emu::stop("a case routes a slot twice");
      routed[s] = c.written[place] = true;
      ring_reference(c.dev() + (size_t)groups[g].expert * kRecord, &c.a[r.token * 768], mask, clamp == 0 ? 16.0f : clamp, r.weight, &c.h[(size_t)place * 4096],
                     &c.y[(size_t)s * 768], &c.terms);
    }
    if (g < read) entries += count, chunks += (count + kRoutes - 1) / kRoutes;
  }
  for (uint32_t t = 0; t < rows; t++) reference_norm(&c.y[(size_t)t * kTopK * 768], kTopK, c.norm.data(), kEps, &c.out[t * 768], &c.reduced);
  return c;
}

float dense(uint64_t r) { return (0.01f + (float)(r % 1000) * 6e-5f) * (r & 0x1000 ? -1.0f : 1.0f); }
float ramp(uint32_t t, uint32_t i) { return (float)(mix(77 + 768 * t + i) % 4001) / 1000.0f - 2.0f; }
Route route(uint32_t j, uint32_t rows) { return {(int32_t)(j * 37 % rows), (int32_t)(j * 5 % kTopK), 0.05f + (float)(mix(j) % 300) * 1e-3f}; }

// Nothing in h and y is open: activations 1, 8, .. 4096 in one place each keep every W1 sum away from zero, so tanhf
// saturates, and every tensor instruction is exact in any order. Ten routes are a batch of eight and one of two.
Case closed() {
  std::vector<Group> groups = {{1, 10, {}}, {0, 1, {{0, {72, 31, 0.29f}}}}};
  for (uint32_t j = 0; j < 10; j++) groups[0].routes.push_back({j, route(j, 73)});
  return make(73, 2, 2, 0.03125f, kMask, 2, groups, [](uint64_t r) { return (r & 1 ? 1.0f : 2.0f) * (r & 2 ? -1.0f : 1.0f); },
              [](uint32_t t, uint32_t i) {
                for (uint32_t k = 0; k < 5; k++)
                  if (i == (t * 5 + k) * 29 % 768) return (float)(1 << 3 * k);
                return 0.0f;
              });
}

// An expert with more routes than a chunk takes, 96 and 4, then one of nine, then a group more than there can be.
Case chunks() {
  std::vector<Group> groups = {{1, 100, {}}, {0, 9, {}}, {0, 1, {{0, {50, 31, 1.0f}}}}};
  for (uint32_t j = 0; j < 100; j++) groups[0].routes.push_back({j, route(j, 100)});
  for (uint32_t j = 0; j < 9; j++) {
    Route r = route(11 * j, 100);  // a token of the first group, in the slot next to its
    r.slot ^= 1;
    groups[1].routes.push_back({j, r});
  }
  return make(100, 2, 2, 0.0f, kMask, 3, groups, dense, ramp);
}

// The ring comes round: 23 chunks of an expert the call does not state lie between chunk 0 and chunk 24, which gets the same
// place. Records a router should not write: tokens and slots out of range, a count past the capacity. A NaN activation
// (token 3), another clamp and mask, weights below zero and -0, a route in the last entry.
Case wrap() {
  const Route bad{73, 0, 1.0f};
  return make(73, 4, 3, 3.0f, 0x0123456789ABCDEFull, 3,
              {{2, 7, {{0, {-1, 0, 1.0f}}, {1, {0, 0, 0.3f}}, {2, bad}, {3, {1, 32, 1.0f}}, {4, {1, 31, -0.5f}}, {5, {2, -1, 1.0f}}, {6, {3, 1, 0.7f}}}},
               {3, 23 * 96, {{0, {5, 5, 0.1f}}, {2207, {6, 6, 0.2f}}}},
               {1, 100000, {{0, {72, 1, 0.5f}}, {4, {0, 3, -0.0f}}, {95, {9, 9, 0.6f}}, {96, {10, 10, 0.7f}}, {216, {2, 2, -0.75f}}}}},
              [](uint64_t r) { return (float)(r % 2001) / 5000.0f - 0.2f; },
              [](uint32_t t, uint32_t i) { return t == 3 && i == 700 ? NAN : (float)(mix(9 + 768 * t + i) % 801) / 100.0f - 4.0f; });
}

// 73 rows × 32 slots cap the empty case at 2,336 groups (95,504 bytes), below the 98,304-byte limit.
Case empty() { return make(73, 1, 2686, 0.0f, kMask, 0, {}, dense, ramp); }

// An output with guards. The first word behind the front guard is aligned to a line.
struct Buffer {
  std::vector<uint32_t> store;
  uint32_t* data;
  size_t words;
  Buffer(size_t n, uint32_t fill) : store(n + 2 * kGuard + 32, fill), words(n) {
    data = (uint32_t*)(((uintptr_t)(store.data() + kGuard) + 127) & ~(uintptr_t)127);
  }
};

struct Call {
  Case& c;
  uint32_t fill;
  Buffer h, y, out, state;  // state: the line kernels' four queues, which must stay, then the ring's words, zero between launches
  SpkRt* rt = emu::runtime(3);
  SpkExpertArgs a = {};
  Call(Case& c, uint32_t fill, bool norm)
      : c(c), fill(fill), h((size_t)kPlaces * kRoutes * 2048, fill), y((size_t)c.rows * kTopK * 768, fill), out((size_t)c.rows * 384, fill),
        state(kQueues + SPK_EXPERT_RING_BYTES / 4, fill) {
    memset(state.data + kQueues, 0, SPK_EXPERT_RING_BYTES);
    free(rt->expert_next);  // the adapter's has no room for the ring's state
    rt->expert_next = state.data;
    a.experts.dev = c.dev(), a.experts.bytes = (uint64_t)c.stated * kRecord, a.experts.stride_bytes = kRecord;
    a.experts.format = SPK_FMT_W25Q2, a.experts.n = 4096, a.experts.k = 768, a.experts.aux = c.mask;
    a.a = c.a.data(), a.groups = c.groups.data(), a.h = h.data, a.y = y.data;
    a.rows = c.rows, a.top_k = kTopK, a.clamp = c.clamp, a.flags = !norm, a.chunk_rows = kChunkRows;
    if (norm) a.out = out.data, a.latent_norm_weight = c.norm.data(), a.eps = kEps;
  }
  static constexpr uint32_t kQueues = 4 * SPK_EXPERT_NEXT_BYTES / 4;

  // The first word that is not what the call leaves: where, or an empty string.
  std::string differs(bool launched) const {
    std::string bad;
    auto scan = [&](const char* what, const Buffer& s, auto expected) {
      for (const uint32_t& at : s.store) {
        const ptrdiff_t i = &at - s.data;
        const uint32_t want = i < 0 || i >= (ptrdiff_t)s.words ? fill : expected((size_t)i);
        if (at == want || !bad.empty()) continue;
        char text[120];
        snprintf(text, sizeof text, "%s word %td: want %08x got %08x", what, i, want, at);
        bad = text;
      }
    };
    scan("state", state, [&](size_t i) { return i < kQueues ? fill : 0; });
    scan("h", h, [&](size_t i) { return launched && c.written[i / 2048] ? c.h[2 * i] | (uint32_t)c.h[2 * i + 1] << 16 : fill; });
    scan("y", y, [&](size_t i) { return launched ? emu::bits<uint32_t>(c.y[i]) : fill; });
    scan("out", out, [&](size_t i) { return !launched || a.flags & 1 ? fill : c.out[2 * i] | (uint32_t)c.out[2 * i + 1] << 16; });
    return bad;
  }
};

std::string run(Case& c) {
  const std::vector<uint8_t> experts = c.experts;
  const std::vector<uint16_t> input = c.a, norm = c.norm;
  const std::vector<int32_t> groups = c.groups;
  emu::weights(c.dev(), (size_t)c.stored * kRecord);
  // Three blocks, of which the first takes every item, then one block. The second call normalizes.
  for (uint32_t call = 1; call < 3; call++) {
    Call k(c, call == 1 ? 0x55555555u : 0xEEEEEEEEu, call == 2);
    emu::B.rng = call;
    k.rt->sm_count = call == 1 ? 3 : 1, k.rt->lane = call == 2, k.rt->pdl = call == 2, k.rt->side_prio = -1;
    const std::string at = "call " + std::to_string(call) + " ";
    if (spk_k_w25_prefill(k.rt, &k.a) != SPK_OK) return at + "refused: " + k.rt->err;
    const std::string bad = k.differs(true);
    if (!bad.empty()) return at + bad;
  }
  if (c.experts != experts || c.a != input || c.norm != norm || c.groups != groups) return "an input changed";
  return "";
}

// Every call that the entry and the ring turn away: the status, the message, and nothing written.
int refusals() {
  Case c = empty();
  Call good(c, 0x55555555u, false);
  SpkRt* rt = good.rt;
  int failed = 0, count = 0;
  auto refuse = [&](SpkStatus status, const std::string& message, auto change) {
    SpkExpertArgs a = good.a;
    rt->err[0] = 0;
    change(a);
    const SpkStatus got = spk_k_w25_prefill(rt, &a);
    count++;
    const std::string bad = good.differs(false);
    if (got == status && rt->err == message && bad.empty()) return;
    printf("refusal \"%s\": got status %d, \"%s\" %s\n", message.c_str(), (int)got, rt->err, bad.c_str());
    failed++;
  };
  auto shift = [](auto& p, int bytes) { p = (std::remove_reference_t<decltype(p)>)((uintptr_t)p + bytes); };
  using A = SpkExpertArgs&;
  const std::string k07 = "K07 ring: ";
  const std::string null = k07 + "null experts, input or groups, or an empty window";
  const std::string record = k07 + "expert record size does not match the geometry";
  const std::string scratch = k07 + "the CUDA expert kernels need the h and y scratch buffers";
  const std::string aligned = k07 + "the input and h must be 4-byte aligned, y 8-byte aligned";
  const std::string norm = k07 + "null output or norm weight";
  auto takes = [&](uint32_t room) { return k07 + "h has room for " + std::to_string(room) + " slots, the ring needs 2304, or the experts are not W25 [4096, 768]"; };
  refuse(SPK_E_INVALID, k07 + "expert format 19", [](A a) { a.experts.format = SPK_FMT_MXFP4; });
  refuse(SPK_E_INVALID, null, [](A a) { a.experts.dev = nullptr; });
  refuse(SPK_E_INVALID, null, [](A a) { a.a = nullptr; });
  refuse(SPK_E_INVALID, null, [](A a) { a.groups = nullptr; });
  refuse(SPK_E_INVALID, null, [](A a) { a.top_k = 0; });
  refuse(SPK_E_INVALID, null, [](A a) { a.top_k = 33; });
  refuse(SPK_E_INVALID, k07 + "expert geometry [4095, 768] is not a multiple of 64", [](A a) { a.experts.n = 4095; });
  refuse(SPK_E_INVALID, record, [](A a) { a.experts.stride_bytes += 16; });
  refuse(SPK_E_UNSUPPORTED, k07 + "expert records are not 4-byte aligned", [&](A a) { shift(a.experts.dev, 2); });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.h = nullptr; });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.y = nullptr; });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.a, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.h, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.y, 4); });
  refuse(SPK_E_INVALID, norm, [](A a) { a.flags = 0; });
  // The ring's own: a slot row too few, records off 16 bytes, another geometry, one expert too many for shared memory.
  refuse(SPK_E_INVALID, takes(2272), [](A a) { a.chunk_rows = 71; });
  refuse(SPK_E_INVALID, takes(2304), [&](A a) { shift(a.experts.dev, 8); });
  refuse(SPK_E_INVALID, takes(2304), [](A a) { a.experts.n = 2048, a.experts.stride_bytes = kRecord / 2; });
  refuse(SPK_E_INVALID, k07 + "98312 bytes of shared memory for 2687 experts", [](A a) { a.rows = 100, a.experts.bytes += kRecord; });
  printf("refusals: %d of %d\n", count - failed, count);
  return failed != 0;
}

// Without fewer rows of h than tokens the same entry takes this file's own kernels, which other tests run.
int no_ring() {
  Case c = empty();
  Call k(c, 0, false);
  k.a.chunk_rows = 0;
  return spk_k_w25_prefill(k.rt, &k.a);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "refusals") return refusals();
  if (mode == "no_ring") return no_ring();
  Case c = mode == "closed" ? closed() : mode == "chunks" ? chunks() : mode == "wrap" ? wrap() : empty();
  if (argc > 2) {  // the reference's own h and y, to freeze
    fwrite(c.h.data(), 2, c.h.size(), stdout), fwrite(c.y.data(), 4, c.y.size(), stdout);
    return 0;
  }
  const std::string bad = run(c);
  printf("%s: %s\n", mode.c_str(), bad.empty() ? "MATCH" : bad.c_str());
  printf("%s: open: %llu tanhf, %llu tensor sums, %llu normalized values\n", mode.c_str(), (unsigned long long)c.terms.tanh, (unsigned long long)c.terms.order,
         (unsigned long long)c.reduced.norm);
  return !bad.empty();
}
