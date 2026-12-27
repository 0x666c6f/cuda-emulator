// The unchanged k06_batch.cu on the CPU emulator, against reference.cpp. Built and judged by check.py.
#ifndef K06_DEFAULT_HINT
#define SPK_L2HINT_K06 0  // plain __ldg, which the emulator checks. The default hint is inline PTX.
#endif
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <cuda_emu.h>  // the adapter's

#ifdef K06_SHARED_LAUNCH
#include "launch_ex.h"  // cudaLaunchKernelEx: common.cuh's own spk_launch_alone runs
#else
#define spk_launch_alone emu::launch  // this file only: the grid, block and shared memory, without the launch configuration
#endif

namespace {
alignas(128) thread_local uint32_t smem[32768];  // the kernels' `extern __shared__` array
}
#include K06_SOURCE

#include <set>
#include <string>

#include "reference.h"

namespace {
constexpr uint32_t kRecord = 1769472, kGuard = 64;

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
  int32_t size;                  // as the record states it
  std::vector<uint8_t> experts;  // a line more than the records, for their alignment
  std::vector<uint16_t> a;
  std::vector<int32_t> groups;
  std::vector<uint16_t> h;  // expected, 0 where `written` is false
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

// `scale(i)` is the i-th scale of the tensor, `activation(token, i)` an input.
template <class S, class A>
Case make(const char* name, uint32_t rows, uint32_t top_k, uint32_t n_experts, float clamp, uint64_t mask, int32_t size,
          const std::vector<Group>& groups, S scale, A activation) {
  Case c = {};
  c.name = name, c.rows = rows, c.top_k = top_k, c.n_experts = n_experts, c.clamp = clamp, c.mask = mask, c.size = size;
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

  // The Groups record, spk_groups_view's: size | expert[limit] | count[limit] | token[slots] | slot[slots] | weight[slots].
  const uint32_t all = rows * top_k, limit = n_experts + (all + 15) / 16, slots = 32 * n_experts + all;
  c.groups.assign(1 + 2 * limit + 3 * slots, -1);
  c.groups[0] = size;
  c.h.assign((size_t)all * 4096, 0);
  c.y.assign((size_t)all * 768, 0.0f);
  c.written.assign(all, false);
  uint32_t entry = 0, batches = 0;
  const uint32_t maxg = std::min(n_experts, all), read = std::min((uint32_t)std::max(size, 0), maxg);
  for (uint32_t g = 0; g < groups.size(); g++) {
    c.groups[1 + g] = groups[g].expert;
    c.groups[1 + limit + g] = groups[g].count;
    const uint32_t count = std::min((uint32_t)std::max(groups[g].count, 0), slots - entry);
    for (uint32_t j = 0; j < groups[g].routes.size(); j++) {
      const Route& r = groups[g].routes[j];
      const uint32_t at = 1 + 2 * limit + entry + j;
      c.groups[at] = r.token, c.groups[at + slots] = r.slot, c.groups[at + 2 * slots] = emu::bits<int32_t>(r.weight);
      if (g >= read || j >= count || (uint32_t)groups[g].expert >= n_experts || (uint32_t)r.token >= rows || (uint32_t)r.slot >= top_k) continue;
      const uint32_t s = r.token * top_k + r.slot;
      if (c.written[s]) emu::stop("a case routes a slot twice");
      c.written[s] = true;
      reference(c.dev() + (size_t)groups[g].expert * kRecord, &c.a[r.token * 768], mask, clamp == 0 ? 16.0f : clamp, r.weight, &c.h[s * 4096], &c.y[s * 768], &c.open);
    }
    if (g < read) entry += count, batches += (count + 7) / 8;
  }
  // Every block of the W2 grid takes one ticket past the last item.
  for (uint32_t sms = 1; sms < 4; sms++) c.w2_queue[sms] = 6 * batches + std::min((maxg + all / 8) * 6, sms);
  return c;
}

std::vector<Route> routes(std::initializer_list<std::pair<int, int>> list) {
  std::vector<Route> r;
  for (auto [t, s] : list) r.push_back({t, s, 0.05f + 0.03f * (float)s + 0.01f * (float)t});
  return r;
}

// Nothing here is open: activations 1, 8, .. 4096 in one place each keep every W1 sum away from zero, so tanhf saturates,
// and every tensor instruction is exact in any order. Expert 1 has nine routes, one more than an item takes.
Case impulse() {
  return make("impulse", 5, 3, 2, 0.03125f, 0x8777788878887888ull, 2,
              {{1, 9, routes({{0, 0}, {1, 2}, {2, 1}, {3, 0}, {4, 2}, {0, 1}, {1, 0}, {2, 2}, {3, 1}})}, {0, 1, routes({{4, 0}})}},
              [](uint64_t r) { return (r & 1 ? 1.0f : 2.0f) * (r & 2 ? -1.0f : 1.0f); },
              [](uint32_t t, uint32_t i) {
                for (uint32_t k = 0; k < 5; k++)
                  if (i == (t * 5 + k) * 29 % 768) return (float)(1 << 3 * k);
                return 0.0f;
              });
}

// Every token shares expert 0, nine share expert 2 and one has expert 1. 24 of 51 slots have no route. Default clamp.
Case window() {
  std::vector<Route> all, nine;
  for (int t = 0; t < 17; t++) all.push_back({t, t % 3, 0.2f + 0.03f * (float)(t % 5)});
  for (int i = 0; i < 9; i++) nine.push_back({16 - 2 * i, (18 - 2 * i) % 3, 0.15f + 0.01f * (float)i});
  return make("window", 17, 3, 3, 0.0f, 0x8777788878887888ull, 3, {{2, 9, nine}, {0, 17, all}, {1, 1, {{1, 0, 0.4f}}}},
              [](uint64_t r) { return (0.01f + (float)(r % 1000) * 6e-5f) * (r & 0x1000 ? -1.0f : 1.0f); },
              [](uint32_t t, uint32_t i) { return (float)(mix(77 + 768 * t + i) % 4001) / 1000.0f - 2.0f; });
}

// Records a router should not write, another clamp and mask, a NaN activation (row 4) and a route in the last entry.
Case edges() {
  std::vector<Route> tail(139, {5, 0, 1.0f});  // the capacity behind the first nine entries
  tail[0] = {4, 1, 0.5f}, tail[1] = {0, 3, -0.0f}, tail[138] = {2, 2, -0.75f};
  return make("edges", 5, 4, 4, 3.0f, 0x0123456789ABCDEFull, 9,
              {{3, 7, {{-1, 0, 1.0f}, {0, 0, 0.3f}, {5, 1, 1.0f}, {1, 4, 1.0f}, {1, 3, -0.5f}, {2, -1, 1.0f}, {3, 1, 0.7f}}},
               {4, 2, routes({{1, 1}, {2, 0}})},
               {1, -5, {}},
               {0, 100000, tail}},
              [](uint64_t r) { return (float)(r % 2001) / 5000.0f - 0.2f; },
              [](uint32_t t, uint32_t i) { return t == 4 && i == 700 ? NAN : (float)(mix(9 + 768 * t + i) % 801) / 100.0f - 4.0f; });
}

// Scratch with guards. The first word behind the front guard is aligned to a line.
struct Scratch {
  std::vector<uint32_t> store;
  uint32_t* data;
  size_t words;
  Scratch(size_t n, uint32_t fill) : store(n + 2 * kGuard + 32, fill), words(n) {
    data = (uint32_t*)(((uintptr_t)(store.data() + kGuard) + 127) & ~(uintptr_t)127);
  }
};

SpkExpertArgs arguments(Case& c, Scratch& h, Scratch& y) {
  SpkExpertArgs a = {};
  a.experts.dev = c.dev(), a.experts.bytes = (uint64_t)c.n_experts * kRecord, a.experts.stride_bytes = kRecord;
  a.experts.format = SPK_FMT_W25Q2, a.experts.n = 4096, a.experts.k = 768, a.experts.aux = c.mask;
  a.a = c.a.data(), a.groups = c.groups.data(), a.h = h.data, a.y = y.data;
  a.rows = c.rows, a.top_k = c.top_k, a.clamp = c.clamp, a.flags = 1;  // no reduction, which is not in this file
  return a;
}

// The first word that is not what a call leaves: where, or an empty string.
std::string differs(const Case& c, const Scratch& h, const Scratch& y, uint32_t fill, bool launched) {
  char text[120];
  auto scan = [&](const char* what, const Scratch& s, auto expected) {
    for (const uint32_t& at : s.store) {
      const ptrdiff_t i = &at - s.data;
      const uint32_t want = i < 0 || i >= (ptrdiff_t)s.words ? fill : expected((size_t)i);
      if (at == want) continue;
      snprintf(text, sizeof text, "%s word %td: want %08x got %08x", what, i, want, at);
      return std::string(text);
    }
    return std::string();
  };
  std::string bad = scan("h", h, [&](size_t i) { return launched && c.written[i / 2048] ? c.h[2 * i] | (uint32_t)c.h[2 * i + 1] << 16 : fill; });
  if (bad.empty())
    bad = scan("y", y, [&](size_t i) {
      if (!launched) return fill;
      return c.written[i / 768] ? emu::bits<uint32_t>(c.y[i]) : i % 768 ? fill : 0x7FC5A17Eu;
    });
  return bad;
}

std::string run(Case& c) {
  const std::vector<uint8_t> experts = c.experts;
  const std::vector<uint16_t> input = c.a;
  const std::vector<int32_t> groups = c.groups;
  SpkRt* rt = emu::runtime(3);
  uint32_t* queue = (uint32_t*)rt->expert_next;
  uint32_t want[4 * SPK_EXPERT_NEXT_BYTES / 4] = {};
  emu::weights(c.dev(), (size_t)c.n_experts * kRecord);
  // The second call finds the queues as the first left them. The third is the other lane's, on one SM.
  const struct { uint64_t seed; uint32_t fill; int lane, sms; } calls[] = {{1, 0x55555555u, 0, 3}, {2, 0xEEEEEEEEu, 0, 3}, {3, 0x55555555u, 1, 1}};
  for (auto& call : calls) {
    const std::string at = "call " + std::to_string(call.seed) + " ";
    Scratch h((size_t)c.rows * c.top_k * 2048, call.fill), y((size_t)c.rows * c.top_k * 768, call.fill);
    const SpkExpertArgs a = arguments(c, h, y);
    emu::B.rng = call.seed;
    rt->lane = call.lane, rt->sm_count = call.sms;
    if (!spk_expert_batch_takes(&a)) return at + "not taken";
    if (spk_expert_batch(rt, &a) != SPK_OK) return at + "refused: " + rt->err;
    const std::string bad = differs(c, h, y, call.fill, true);
    if (!bad.empty()) return at + bad;
    want[call.lane * 2 * 32 + 32] = c.w2_queue[call.sms];
    for (uint32_t i = 0; i < 128; i++)
      if (queue[i] != want[i]) return at + "queue word " + std::to_string(i) + ": want " + std::to_string(want[i]) + " got " + std::to_string(queue[i]);
  }
  if (c.experts != experts || c.a != input || c.groups != groups) return "an input changed";
  return "";
}

// Every argument the launcher turns away: the status, the message, and nothing written.
int refusals() {
  Case c = impulse();
  SpkRt* rt = emu::runtime(3);
  Scratch h((size_t)c.rows * c.top_k * 2048, 0x55555555u), y((size_t)c.rows * c.top_k * 768, 0x55555555u);
  const SpkExpertArgs good = arguments(c, h, y);
  int failed = 0, count = 0;
  auto refuse = [&](SpkStatus status, const char* message, auto change) {
    SpkExpertArgs a = good;
    change(a);
    rt->err[0] = 0;
    const SpkStatus got = spk_expert_batch(rt, &a);
    count++;
    uint32_t used = 0;
    for (uint32_t i = 0; i < 128; i++) used |= ((uint32_t*)rt->expert_next)[i];
    if (got == status && std::string(rt->err) == std::string("K06 batch: ") + message && !used && differs(c, h, y, 0x55555555u, false).empty()) return;
    printf("refusal \"%s\": got status %d, \"%s\"\n", message, (int)got, rt->err);
    failed++;
  };
  auto shift = [](auto& p, int bytes) { p = (std::remove_reference_t<decltype(p)>)((uintptr_t)p + bytes); };
  using A = SpkExpertArgs&;
  const char* empty = "null experts, input or groups, or an empty window";
  const char* record = "expert record size does not match the geometry";
  const char* scratch = "the CUDA expert kernels need the h and y scratch buffers";
  const char* aligned = "the input and h must be 4-byte aligned, y 8-byte aligned";
  const char* norm = "null output or norm weight";
  refuse(SPK_E_INVALID, "expert format 19", [](A a) { a.experts.format = SPK_FMT_MXFP4; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.experts.dev = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.a = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.groups = nullptr; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.rows = 0; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.top_k = 0; });
  refuse(SPK_E_INVALID, empty, [](A a) { a.top_k = 33; });
  refuse(SPK_E_INVALID, "expert geometry [4095, 768] is not a multiple of 64", [](A a) { a.experts.n = 4095; });
  refuse(SPK_E_INVALID, "expert geometry [4096, 0] is not a multiple of 64", [](A a) { a.experts.k = 0; });
  refuse(SPK_E_INVALID, record, [](A a) { a.experts.stride_bytes += 4; });
  refuse(SPK_E_INVALID, record, [](A a) { a.experts.bytes += 4; });
  refuse(SPK_E_UNSUPPORTED, "expert records are not 4-byte aligned", [&](A a) { shift(a.experts.dev, 2); });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.h = nullptr; });
  refuse(SPK_E_INVALID, scratch, [](A a) { a.y = nullptr; });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.a, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.h, 2); });
  refuse(SPK_E_UNSUPPORTED, aligned, [&](A a) { shift(a.y, 4); });
  refuse(SPK_E_INVALID, norm, [](A a) { a.flags = 0; });
  refuse(SPK_E_INVALID, norm, [&](A a) { a.flags = 0, a.out = h.data; });

  auto takes = [&](bool want, const char* what, auto change) {
    SpkExpertArgs a = good;
    change(a);
    count++;
    if (spk_expert_batch_takes(&a) == want) return;
    printf("spk_expert_batch_takes: wrong for %s\n", what);
    failed++;
  };
  takes(true, "five rows", [](A) {});
  takes(false, "four rows", [](A a) { a.rows = 4; });
  takes(false, "MXFP4", [](A a) { a.experts.format = SPK_FMT_MXFP4; });
  takes(false, "2048 rows", [](A a) { a.experts.n = 2048; });
  takes(false, "704 columns", [](A a) { a.experts.k = 704; });
  printf("refusals: %d of %d\n", count - failed, count);
  return failed != 0;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  emu::shared_region(smem, sizeof smem);
  if (mode == "refusals") return refusals();
  if (mode == "one_route" || mode == "unregistered") {  // for the runs that have to stop the process
    Case c = impulse();
    Scratch h((size_t)c.rows * c.top_k * 2048, 0), y((size_t)c.rows * c.top_k * 768, 0);
    const SpkExpertArgs a = arguments(c, h, y);
    // The last record's last word is a scale of W2.
    emu::weights(c.dev(), (size_t)c.n_experts * kRecord - (mode == "unregistered" ? 4 : 0));
    return spk_expert_batch(emu::runtime(1), &a);
  }
  int failed = 0;
  for (auto make_case : {impulse, window, edges}) {
    Case c = make_case();
    if (mode == "expected") {  // the reference's own bytes, to freeze
      for (uint32_t s = 0; s < c.written.size(); s++)
        if (c.written[s]) fwrite(&c.h[s * 4096], 2, 4096, stdout), fwrite(&c.y[s * 768], 4, 768, stdout);
      return 0;  // of the case in which nothing is open
    }
    const std::string bad = run(c);
    printf("%s: %s\n", c.name, bad.empty() ? "MATCH" : bad.c_str());
    if (mode == "open") printf("%s: %llu open tanhf, %llu open sums\n", c.name, (unsigned long long)c.open.tanh, (unsigned long long)c.open.order);
    fflush(stdout);
    failed |= !bad.empty();
  }
  return failed;
}
