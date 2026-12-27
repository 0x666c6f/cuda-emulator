// SPDX-License-Identifier: Apache-2.0
// The five calls of expert_ring.rs, a_scratch_smaller_than_the_ring_is_refused, through the entries of the unchanged
// k06_experts.cu. Prints what each call returned, launched and changed. Built and judged by check.py.
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
namespace {
std::string launched;  // the names of the launches of a call. check.py renames spk_launched to traced_launch

// The kernels' `extern __shared__` arrays. Of this file's kernels only the reduction runs, on the second.
thread_local uint32_t smem[1];
alignas(128) thread_local float sum_s[2048];
struct RedP;

int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset of k06_experts.cu"); }

#undef spk_launch
template <class... K, class... A>
void experts_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (!std::is_same_v<void(K...), void(RedP)>) return;  // named by its spk_launched, not run
  emu::shared_region(sum_s, sizeof sum_s);
  emu::launch(rt, kernel, grid, block, bytes, args...);
}
}  // namespace
#define spk_launch experts_launch
#define spk_launch_alone experts_launch
#include "k06_experts.cu"

SpkStatus traced_launch(SpkRt*, const char* what) {
  launched += (launched.empty() ? "" : ", ") + std::string(what);
  return SPK_OK;
}

// Files that none of the five calls reaches. The one question that a fault below makes a call ask, whether k06_batch.cu
// takes three rows, has that file's answer: it starts at five.
bool spk_expert_batch_takes(const SpkExpertArgs* a) {
  if (a->rows != 3) emu::stop("k06_batch.cu");
  return false;
}
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { emu::stop("k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
SpkStatus spk_mxfp4_prefill(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs* a) {
  if (a->experts.format != SPK_FMT_W25Q2) emu::stop("k08_batch.cu");
  return false;
}
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }

namespace {
constexpr uint32_t kMid = 4096, kLat = 768, kTopK = 10, kExperts = 4, kRows = 240, kRecord = 1769472, kGuard = 4096, kFill = 0xC5C5C5C5;

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// Bytes on a line boundary between two guards.
struct Buffer {
  const char* name;
  std::vector<uint8_t> store;
  uint8_t* data;
  size_t size;
  Buffer(const char* name, size_t n, uint8_t fill) : name(name), store(n + 2 * kGuard + 128, 0x5A), size(n) {
    data = (uint8_t*)(((uintptr_t)store.data() + kGuard + 127) & ~(uintptr_t)127);
    memset(data, fill, n);
  }
  template <class T>
  void put(size_t i, T v) { memcpy(data + i * sizeof v, &v, sizeof v); }
  template <class T>
  T get(size_t i) const {
    T v;
    memcpy(&v, data + i * sizeof v, sizeof v);
    return v;
  }
  bool guarded() const {
    for (const uint8_t& at : store)
      if ((&at < data || &at >= data + size) && at != 0x5A) return false;
    return true;
  }
};

// The Rust test's inputs: `experts(b, 4)` and `call(b, w, 240, &routes_of(&[40, 1], 240), true)`.
struct Pass {
  static constexpr uint32_t kLimit = kExperts + kRows * kTopK / 16, kSlots = 32 * kExperts + kRows * kTopK;
  const uint32_t room = (spk_expert_ring_slots() + kTopK - 1) / kTopK;  // rows of h
  Buffer experts{"experts", (size_t)kExperts * kRecord, 0}, a{"a", kRows * kLat * 2, 0}, norm{"norm", kLat * 2, 0};
  Buffer groups{"groups", 4 * (1 + 2 * kLimit + 3 * kSlots), 0};
  Buffer h{"h", (size_t)room * kTopK * kMid * 2, (uint8_t)kFill}, y{"y", (size_t)kRows * kTopK * kLat * 4, (uint8_t)kFill};
  Buffer out{"out", kRows * kLat * 2, (uint8_t)kFill};
  Buffer state{"state", 4 * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES, 0};
  std::vector<bool> routed = std::vector<bool>(kRows * kTopK);
  SpkExpertArgs args = {};

  Pass() {
    for (uint32_t i = 0; i < experts.size / 8; i++) experts.put(i, mix(i));
    for (uint32_t e = 0; e < kExperts; e++)
      for (uint32_t lo : {786432u, 1671168u})
        for (uint32_t j = 0; j < 49152; j++) {
          const uint64_t r = mix(e * 7000003ull + lo + j);
          const float scale = (0.01f + (float)(r % 1000) * 6e-5f) * (r & 0x1000 ? -1.0f : 1.0f);
          experts.put(((size_t)e * kRecord + lo) / 2 + j, (uint16_t)emu::half_rn(scale));
        }
    for (uint32_t i = 0; i < kRows * kLat; i++)
      a.put(i, (uint16_t)emu::half_rn(ldexpf((float)(mix(313 + i) % 4001) / 1000.0f - 2.0f, 2 - (int)(mix(77 + i) % 18))));
    for (uint32_t i = 0; i < kLat; i++) {
      const uint32_t b = emu::bits<uint32_t>(0.8f + (float)(i % 7) * 0.05f);
      norm.put(i, (uint16_t)((b + 0x7FFF + (b >> 16 & 1)) >> 16));
    }
    // 40 rows chose expert 0 and one row expert 1, each 97 rows after the last. 240 rows have a first slot free.
    // In the record the routes of an expert are in the order of their rows.
    float weight[2][kRows] = {};
    uint32_t at = 0;
    for (uint32_t i = 0; i < 41; i++) {
      at = (at + 97) % kRows;
      weight[i == 40][at] = 0.02f + (float)(mix((uint64_t)(i == 40) << 32 | at) % 300) * 1e-3f;
    }
    groups.put(0, 2);
    uint32_t entry = 0;
    for (int e = 0; e < 2; e++) {
      groups.put(1 + e, e), groups.put(1 + kLimit + e, e ? 1 : 40);
      for (uint32_t t = 0; t < kRows; t++) {
        if (weight[e][t] == 0) continue;
        groups.put(1 + 2 * kLimit + entry, t);  // its slot is 0
        groups.put(1 + 2 * kLimit + 2 * kSlots + entry++, weight[e][t]);
        if (routed[t * kTopK]) emu::stop("a slot routed twice");
        routed[t * kTopK] = true;
      }
    }
    if (entry != 41) emu::stop("not the test's routes");
    args.experts.dev = experts.data, args.experts.bytes = experts.size, args.experts.format = SPK_FMT_W25Q2;
    args.experts.n = kMid, args.experts.k = kLat, args.experts.stride_bytes = kRecord, args.experts.aux = 0x8777788878887888ull;
    args.a = a.data, args.groups = groups.data, args.h = h.data, args.y = y.data, args.out = out.data;
    args.latent_norm_weight = norm.data, args.eps = 1e-5f, args.clamp = 16.0f;
    args.rows = kRows, args.chunk_rows = room, args.top_k = kTopK;
  }
  std::vector<Buffer*> all() { return {&experts, &a, &norm, &groups, &h, &y, &out, &state}; }

  // y and out have the form of a finished pass: the slots without a route are zero, every other value is finite and
  // written. The bits are not compared: that is tests/k07_ring.
  bool finished() const {
    for (uint32_t s = 0; s < kRows * kTopK; s++)
      for (uint32_t i = 0; i < kLat; i++) {
        const uint32_t v = y.get<uint32_t>((size_t)s * kLat + i);
        if (routed[s] ? !std::isfinite(emu::bits<float>(v)) || v == kFill : v != 0) return false;
      }
    for (uint32_t i = 0; i < kRows * kLat; i++)
      if (const uint16_t v = out.get<uint16_t>(i); v == (uint16_t)kFill || (v & 0x7F80) == 0x7F80) return false;
    return true;
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  Pass p;
  SpkRt* rt = emu::runtime(3);
  free(rt->expert_next);
  rt->expert_next = p.state.data;
  emu::B.rng = atoi(argv[1]);
  emu::weights(p.experts.data, p.experts.size);

  auto call = [&](const char* name, SpkStatus (*entry)(SpkRt*, const SpkExpertArgs*), const SpkExpertArgs& args) {
    std::vector<std::vector<uint8_t>> before;
    for (Buffer* b : p.all()) before.push_back(b->store);
    rt->err[0] = 0;
    launched.clear();
    const SpkStatus status = entry(rt, &args);
    std::string changed;
    for (size_t i = 0; i < before.size(); i++) {
      const Buffer& b = *p.all()[i];
      if (b.store != before[i]) changed += (changed.empty() ? "" : ", ") + std::string(b.name) + (b.guarded() ? "" : " guard");
    }
    printf("%s | %d | %s | %s | %s\n", name, (int)status, rt->err, launched.c_str(), changed.c_str());
  };
  auto with = [](SpkExpertArgs a, uint32_t rows, uint32_t room) {
    a.rows = rows, a.chunk_rows = room;
    return a;
  };
  call("240 rows, room for 9, W25 prefill", spk_k_w25_prefill, with(p.args, kRows, 9));
  call("240 rows, the ring's room, W25 prefill", spk_k_w25_prefill, p.args);
  printf("room for %u rows, a finished pass: %s\n", p.room, p.finished() ? "yes" : "no");
  const SpkExpertArgs step = with(p.args, 3, 2);
  SpkExpertArgs drafter = step;
  drafter.experts.format = SPK_FMT_MXFP4, drafter.experts.aux = 0;
  call("3 rows, room for 2, W25 decode", spk_k_w25_decode, step);
  call("3 rows, room for 2, W25 prefill", spk_k_w25_prefill, step);
  call("3 rows, room for 2, MXFP4", spk_k_mxfp4_moe, drafter);
}
