// The W25 line kernel of the unchanged k06_experts.cu on the CPU emulator, through spk_k_w25_decode, against
// reference.cpp. Built and judged by check.py.
#ifndef K06_DEFAULT_HINT
#define SPK_L2HINT_K06 0  // plain __ldg, which the emulator checks. The default hint is inline PTX.
#endif
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <string>
#include <type_traits>

#include "launch_ex.h"

// What the rest of the file needs to compile and link: k_expert_gemm's make_float4, the clearing of the queues after a
// failed stage, and the kernels of other files, which are refused here and never replaced by another kernel.
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
namespace {
alignas(128) thread_local uint32_t smem[32768];  // the kernels' `extern __shared__` arrays
alignas(128) thread_local float sum_s[32768];
struct RedP;

int cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t) {
  if (value || bytes != 2 * SPK_EXPERT_NEXT_BYTES) emu::stop("a memset that is not of a lane's queues");
  memset(p, 0, bytes);
  return 0;
}

// common.cuh's own spk_launch, with the emulator told which shared array the kernel has.
#undef spk_launch
template <class... K, class... A>
void line_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (std::is_same_v<void(K...), void(RedP)>) emu::shared_region(sum_s, sizeof sum_s);
  spk_launch(rt, kernel, grid, block, bytes, args...);
  emu::shared_region(smem, sizeof smem);
}
#define spk_launch line_launch
}  // namespace
#include K06_SOURCE

static SpkStatus elsewhere(SpkRt* rt, const char* what) { return spk_fail(rt, SPK_E_UNSUPPORTED, "not in this test: %s", what); }
bool spk_expert_batch_takes(const SpkExpertArgs* a) { return a->rows > 4; }  // as k06_batch.cu's for these experts
SpkStatus spk_expert_batch(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k06_batch.cu"); }
SpkStatus spk_expert_ring(SpkRt* rt, const SpkExpertArgs*, void*) { return elsewhere(rt, "k07_ring.cu"); }
SpkStatus spk_columns_w2(SpkRt* rt, const SpkExpertArgs*, bool, bool) { return elsewhere(rt, "k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs* a) { return a->experts.format != SPK_FMT_W25Q2; }
SpkStatus spk_mxfp4_batch_w1(SpkRt* rt, const SpkExpertArgs*) { return elsewhere(rt, "k08_batch.cu"); }
bool spk_s2_takes(const SpkExpertArgs*) { return true; }
SpkStatus spk_s2_experts(SpkRt* rt, const SpkExpertArgs*, uint32_t) { return elsewhere(rt, "k08_s2.cu"); }

#include "reference.h"

namespace {
constexpr uint32_t kRecord = 1769472, kGuard = 64;
constexpr float kEps = 1e-5f;

struct Route {
  int32_t token, slot;
  float weight;
};
struct Group {
  int32_t expert, count;
  std::vector<Route> routes;
};

struct Case {
  const char* name;
  uint32_t rows, top_k, n_experts;
  float clamp;
  uint64_t mask;
  std::vector<uint8_t> experts;  // a line more than the records, for their alignment
  std::vector<uint16_t> a, norm;
  std::vector<int32_t> groups;
  std::vector<uint16_t> h, out;  // expected; h is 0 where `written` is false
  std::vector<float> y;
  std::vector<bool> written;
  uint32_t w2_queue[4];  // by SMs: what the last stage leaves
  Open open;

  uint8_t* dev() { return (uint8_t*)(((uintptr_t)experts.data() + 127) & ~(uintptr_t)127); }
};

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
uint16_t half(float v) { return emu::half_rn(v); }

// `size` is the number of groups as the record states it, `scale(i)` the i-th scale of the tensor, `activation(token, i)`
// an input.
template <class S, class A>
Case make(const char* name, uint32_t rows, uint32_t top_k, uint32_t n_experts, float clamp, uint64_t mask, int32_t size,
          const std::vector<Group>& groups, S scale, A activation) {
  Case c = {};
  c.name = name, c.rows = rows, c.top_k = top_k, c.n_experts = n_experts, c.clamp = clamp, c.mask = mask;
  c.experts.resize((size_t)n_experts * kRecord + 128);
  for (uint32_t e = 0; e < n_experts; e++) {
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
  const uint32_t all = rows * top_k, limit = n_experts + (all + 15) / 16, slots = 32 * n_experts + all;
  c.groups.assign(1 + 2 * limit + 3 * slots, -1);
  c.groups[0] = size;
  c.h.assign((size_t)all * 4096, 0);
  c.y.assign((size_t)all * 768, 0.0f);
  c.out.assign((size_t)rows * 768, 0);
  c.written.assign(all, false);
  uint32_t entries = 0;
  const uint32_t read = std::min((uint32_t)std::max(size, 0), std::min(n_experts, all));
  for (uint32_t g = 0; g < groups.size(); g++) {
    c.groups[1 + g] = groups[g].expert;
    c.groups[1 + limit + g] = groups[g].count;
    const uint32_t count = std::min((uint32_t)std::max(groups[g].count, 0), slots - entries);
    for (uint32_t j = 0; j < groups[g].routes.size(); j++) {
      const Route& r = groups[g].routes[j];
      const uint32_t at = 1 + 2 * limit + entries + j;
      c.groups[at] = r.token, c.groups[at + slots] = r.slot, c.groups[at + 2 * slots] = emu::bits<int32_t>(r.weight);
      if (g >= read || j >= count || (uint32_t)groups[g].expert >= n_experts || (uint32_t)r.token >= rows || (uint32_t)r.slot >= top_k) continue;
      const uint32_t s = r.token * top_k + r.slot;
      if (c.written[s]) emu::stop("a case routes a slot twice");
      c.written[s] = true;
      reference(c.dev() + (size_t)groups[g].expert * kRecord, &c.a[r.token * 768], mask, clamp == 0 ? 16.0f : clamp, r.weight, &c.h[s * 4096], &c.y[s * 768], &c.open);
    }
    if (g < read) entries += count;
  }
  for (uint32_t t = 0; t < rows; t++) reference_norm(&c.y[t * top_k * 768], top_k, c.norm.data(), kEps, &c.out[t * 768], &c.open);
  // W2: 48 items a route, live or not. Each block of as few rounds as the grid allows takes one ticket past the last.
  for (uint32_t sms = 1; sms < 4; sms++) {
    const uint32_t items = 48 * entries, rounds = (items + sms - 1) / sms;
    c.w2_queue[sms] = items + (items + rounds - 1) / rounds;
  }
  return c;
}

float dense(uint64_t r) { return (0.01f + (float)(r % 1000) * 6e-5f) * (r & 0x1000 ? -1.0f : 1.0f); }
float ramp(uint32_t t, uint32_t i) { return (float)(mix(77 + 768 * t + i) % 4001) / 1000.0f - 2.0f; }

// One token: a W1 item takes one route, and the launches are dependent ones.
Case single() {
  return make("single", 1, 4, 3, 0.0f, 0x8777788878887888ull, 3, {{2, 1, {{0, 2, 0.45f}}}, {0, 1, {{0, 0, 0.3f}}}, {1, 1, {{0, 3, 0.25f}}}}, dense, ramp);
}

// Nothing in h and y is open: activations 1, 8, .. 4096 in one place each keep every W1 sum away from zero, so tanhf
// saturates, and every tensor instruction is exact in any order. Expert 1 has four routes, one more than an item takes.
Case impulse() {
  return make("impulse", 3, 2, 2, 0.03125f, 0x8777788878887888ull, 2, {{1, 4, {{2, 0, 0.05f}, {0, 1, 0.11f}, {1, 1, 0.17f}, {0, 0, 0.23f}}}, {0, 1, {{1, 0, 0.29f}}}},
              [](uint64_t r) { return (r & 1 ? 1.0f : 2.0f) * (r & 2 ? -1.0f : 1.0f); },
              [](uint32_t t, uint32_t i) {
                for (uint32_t k = 0; k < 5; k++)
                  if (i == (t * 5 + k) * 29 % 768) return (float)(1 << 3 * k);
                return 0.0f;
              });
}

// The most tokens the line kernel gets. Four, three and two of them share an expert. 3 of 12 slots have no route.
Case window() {
  return make("window", 4, 3, 3, 0.0f, 0x8777788878887888ull, 3,
              {{1, 3, {{3, 0, 0.21f}, {0, 2, 0.34f}, {1, 1, 0.18f}}}, {2, 4, {{0, 0, 0.4f}, {1, 0, 0.27f}, {2, 0, 0.55f}, {3, 2, 0.13f}}}, {0, 2, {{2, 1, 0.31f}, {0, 1, 0.09f}}}},
              dense, ramp);
}

// Records a router should not write, with a hole in an item of three routes. Another clamp and mask, a NaN activation
// (token 3), and a route in the last entry.
Case edges() {
  std::vector<Route> tail(135, {4, 0, 1.0f});  // the capacity behind the first nine entries
  tail[0] = {2, 1, 0.5f}, tail[1] = {0, 3, -0.0f}, tail[134] = {2, 2, -0.75f};
  return make("edges", 4, 4, 4, 3.0f, 0x0123456789ABCDEFull, 9,
              {{3, 7, {{-1, 0, 1.0f}, {0, 0, 0.3f}, {4, 1, 1.0f}, {1, 4, 1.0f}, {1, 3, -0.5f}, {2, -1, 1.0f}, {3, 1, 0.7f}}},
               {4, 2, {{1, 1, 0.1f}, {2, 0, 0.2f}}},
               {1, -5, {}},
               {0, 100000, tail}},
              [](uint64_t r) { return (float)(r % 2001) / 5000.0f - 0.2f; },
              [](uint32_t t, uint32_t i) { return t == 3 && i == 700 ? NAN : (float)(mix(9 + 768 * t + i) % 801) / 100.0f - 4.0f; });
}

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
  Buffer h, y, out;
  SpkExpertArgs a = {};
  Call(Case& c, uint32_t fill, bool norm = false)
      : c(c), fill(fill), h((size_t)c.rows * c.top_k * 2048, fill), y((size_t)c.rows * c.top_k * 768, fill), out((size_t)c.rows * 384, fill) {
    a.experts.dev = c.dev(), a.experts.bytes = (uint64_t)c.n_experts * kRecord, a.experts.stride_bytes = kRecord;
    a.experts.format = SPK_FMT_W25Q2, a.experts.n = 4096, a.experts.k = 768, a.experts.aux = c.mask;
    a.a = c.a.data(), a.groups = c.groups.data(), a.h = h.data, a.y = y.data;
    a.rows = c.rows, a.top_k = c.top_k, a.clamp = c.clamp, a.flags = !norm;
    if (norm) a.out = out.data, a.latent_norm_weight = c.norm.data(), a.eps = kEps, a.chunk_rows = c.rows;
  }

  // The first word that is not what the call leaves: where, or an empty string.
  std::string differs(bool launched) const {
    std::string bad;
    auto scan = [&](const char* what, const Buffer& s, auto expected) {
      for (const uint32_t& at : s.store) {
        const ptrdiff_t i = &at - s.data;
        const uint32_t want = !launched || i < 0 || i >= (ptrdiff_t)s.words ? fill : expected((size_t)i);
        if (at == want || !bad.empty()) continue;
        char text[120];
        snprintf(text, sizeof text, "%s word %td: want %08x got %08x", what, i, want, at);
        bad = text;
      }
    };
    scan("h", h, [&](size_t i) { return c.written[i / 2048] ? c.h[2 * i] | (uint32_t)c.h[2 * i + 1] << 16 : fill; });
    scan("y", y, [&](size_t i) { return emu::bits<uint32_t>(c.y[i]); });
    scan("out", out, [&](size_t i) { return a.flags ? fill : c.out[2 * i] | (uint32_t)c.out[2 * i + 1] << 16; });
    return bad;
  }
};

std::string run(Case& c) {
  const std::vector<uint8_t> experts = c.experts;
  const std::vector<uint16_t> input = c.a, norm = c.norm;
  const std::vector<int32_t> groups = c.groups;
  SpkRt* rt = emu::runtime(3);
  uint32_t* queue = (uint32_t*)rt->expert_next;
  uint32_t want[4 * SPK_EXPERT_NEXT_BYTES / 4] = {};
  emu::weights(c.dev(), (size_t)c.n_experts * kRecord);
  // The second call finds the queues as the first left them. The third is the other lane's, on one SM, and normalizes.
  const struct { uint64_t seed; uint32_t fill; int lane, sms; } calls[] = {{1, 0x55555555u, 0, 3}, {2, 0xEEEEEEEEu, 0, 3}, {3, 0x55555555u, 1, 1}};
  for (auto& call : calls) {
    const std::string at = "call " + std::to_string(call.seed) + " ";
    Call k(c, call.fill, call.lane);
    emu::B.rng = call.seed;
    rt->lane = call.lane, rt->sm_count = call.sms, rt->pdl = call.seed != 1, rt->side_prio = -1;
    if (spk_k_w25_decode(rt, &k.a) != SPK_OK) return at + "refused: " + rt->err;
    const std::string bad = k.differs(true);
    if (!bad.empty()) return at + bad;
    want[call.lane * 64 + 32] = c.w2_queue[call.sms];
    for (uint32_t i = 0; i < 128; i++)
      if (queue[i] != want[i]) return at + "queue word " + std::to_string(i) + ": want " + std::to_string(want[i]) + " got " + std::to_string(queue[i]);
  }
  if (c.experts != experts || c.a != input || c.norm != norm || c.groups != groups) return "an input changed";
  return "";
}

// Every call the entry turns away or gives to another file: the status, the message, no output written, and the queues.
int refusals() {
  Case c = impulse();
  SpkRt* rt = emu::runtime(3);
  Call good(c, 0x55555555u);
  uint32_t* queue = (uint32_t*)rt->expert_next;
  int failed = 0, count = 0;
  // `cleared`: the queues of the call's lane are set back to 0. The others keep their 7.
  auto refuse = [&](SpkStatus status, const std::string& message, auto change, bool cleared = false) {
    SpkExpertArgs a = good.a;
    rt->err[0] = 0, rt->lane = 1, rt->capturing = 0;
    change(a);
    for (uint32_t i = 0; i < 128; i++) queue[i] = 7;
    const SpkStatus got = spk_k_w25_decode(rt, &a);
    count++;
    bool same = true;
    for (uint32_t i = 0; i < 128; i++) same &= queue[i] == (cleared && i >= 64 ? 0 : 7);
    if (got == status && rt->err == message && same && good.differs(false).empty()) return;
    printf("refusal \"%s\": got status %d, \"%s\"%s\n", message.c_str(), (int)got, rt->err, same ? "" : ", other queues");
    failed++;
  };
  auto shift = [](auto& p, int bytes) { p = (std::remove_reference_t<decltype(p)>)((uintptr_t)p + bytes); };
  using A = SpkExpertArgs&;
  const std::string k06 = "K06 w25_decode: ";
  const std::string empty = k06 + "null experts, input or groups, or an empty window";
  const std::string record = k06 + "expert record size does not match the geometry";
  const std::string scratch = k06 + "the CUDA expert kernels need the h and y scratch buffers";
  const std::string aligned = k06 + "the input and h must be 4-byte aligned, y 8-byte aligned";
  const std::string norm = k06 + "null output or norm weight";
  refuse(SPK_E_INVALID, k06 + "expert format 19", [](A a) { a.experts.format = SPK_FMT_MXFP4; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.experts.dev = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.a = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.groups = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.rows = 0; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.top_k = 0; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.top_k = 33; });
  refuse(SPK_E_INVALID, k06 + "expert geometry [4095, 768] is not a multiple of 64", [](A a) { a.experts.n = 4095; });
  refuse(SPK_E_INVALID, k06 + "expert geometry [4096, 0] is not a multiple of 64", [](A a) { a.experts.k = 0; });
  refuse(SPK_E_INVALID, record, [](A a) { a.experts.stride_bytes += 4; });
  refuse(SPK_E_INVALID, record, [](A a) { a.experts.bytes += 4; });
  refuse(SPK_E_UNSUPPORTED, k06 + "expert records are not 4-byte aligned", [&](A a) { shift(a.experts.dev, 2); });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.h = nullptr; });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.y = nullptr; });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.a, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.h, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.y, 4); });
  refuse(SPK_E_INVALID, norm, [](A a) { a.flags = 0; });
  refuse(SPK_E_INVALID, norm, [&](A a) { a.flags = 0, a.out = good.out.data; });
  refuse(SPK_E_INVALID, k06 + "latent width 8256 exceeds the reduction's shared memory", [](A a) {
    a.experts.n = 64, a.experts.k = 8256;
    a.experts.bytes = a.experts.stride_bytes = 2 * (64 * 8256 / 4) + 2 * (64 * 129 * 2);
  });
  refuse(SPK_E_UNSUPPORTED, "not in this test: k07_ring.cu", [](A a) { a.chunk_rows = 1; });
  refuse(SPK_E_UNSUPPORTED, "not in this test: k06_batch.cu", [](A a) { a.rows = 5; }, true);
  refuse(SPK_E_UNSUPPORTED, "not in this test: k06_batch.cu", [&](A a) { a.rows = 5, rt->capturing = 1; });
  rt->err[0] = 0;
  count += 2;
  if (spk_k_w25_decode(rt, nullptr) != SPK_E_INVALID || std::string(rt->err) != "K06: null arguments") failed++, puts("refusal of null arguments");
  if (spk_k_w25_decode(nullptr, &good.a) != SPK_E_INVALID) failed++, puts("refusal of a null runtime");
  printf("refusals: %d of %d\n", count - failed, count);
  return failed != 0;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  emu::shared_region(smem, sizeof smem);
  if (mode == "refusals") return refusals();
  if (mode == "one_call" || mode == "unregistered" || mode == "prefill") {  // for the runs that have to stop the process
    Case c = impulse();
    Call k(c, 0);
    // The last record's last word is a scale of W2.
    emu::weights(c.dev(), (size_t)c.n_experts * kRecord - (mode == "unregistered" ? 4 : 0));
    return mode == "prefill" ? spk_k_w25_prefill(emu::runtime(1), &k.a) : spk_k_w25_decode(emu::runtime(1), &k.a);
  }
  if (mode == "expected") {  // the reference's own h and y, to freeze, of the case in which nothing is open
    Case c = impulse();
    for (uint32_t s = 0; s < c.written.size(); s++)
      if (c.written[s]) fwrite(&c.h[s * 4096], 2, 4096, stdout), fwrite(&c.y[s * 768], 4, 768, stdout);
    return 0;
  }
  int failed = 0;
  for (auto make_case : {single, impulse, window, edges}) {
    Case c = make_case();
    const std::string bad = run(c);
    printf("%s: %s\n", c.name, bad.empty() ? "MATCH" : bad.c_str());
    if (mode == "open")
      printf("%s: open: %llu tanhf, %llu tensor sums, %llu scaled sums, %llu normalized values\n", c.name, (unsigned long long)c.open.tanh,
             (unsigned long long)c.open.order, (unsigned long long)c.open.fused, (unsigned long long)c.open.norm);
    fflush(stdout);
    failed |= !bad.empty();
  }
  return failed;
}
