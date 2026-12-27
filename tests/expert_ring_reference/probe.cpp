// SPDX-License-Identifier: Apache-2.0
// The one W25 prefill call of expert_ring.rs, a_pass_through_the_ring_meets_the_reference, through the unchanged k06_experts.cu
// and k07_ring.cu. Reads the inputs of expected.cpp from the current directory and writes y and out. Judged by check.py.
//   probe SEED SMS PREFIX
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

#include <string>
#include <type_traits>
#include <vector>

static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
namespace {
std::string launched;  // check.py renames spk_launched to traced_launch

// The kernels' `extern __shared__` arrays. Of this file's kernels only the reduction runs, on the second.
thread_local uint32_t smem[1];
alignas(128) thread_local float sum_s[2048];
struct RedP;

int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset of k06_experts.cu"); }

#undef spk_launch
template <class... K, class... A>
void experts_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if (!std::is_same_v<void(K...), void(RedP)>) emu::stop("a kernel of k06_experts.cu other than the reduction");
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

// Files that the call does not reach.
bool spk_expert_batch_takes(const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { emu::stop("k06_batch.cu"); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { emu::stop("k08_columns.cu"); }
bool spk_mxfp4_prefill_takes(const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
SpkStatus spk_mxfp4_prefill(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_prefill.cu"); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { emu::stop("k08_batch.cu"); }
bool spk_s2_takes(const SpkExpertArgs*) { emu::stop("k08_s2.cu"); }
SpkStatus spk_s2_experts(SpkRt*, const SpkExpertArgs*, uint32_t) { emu::stop("k08_s2.cu"); }

namespace {
constexpr uint32_t kMid = 4096, kLat = 768, kTopK = 10, kRows = 240, kRecord = 1769472, kGuard = 4096;

std::vector<uint8_t> read(const char* name) {
  FILE* f = fopen(name, "rb");
  if (!f || fseek(f, 0, SEEK_END)) exit(3);
  std::vector<uint8_t> v(ftell(f));
  rewind(f);
  if (fread(v.data(), 1, v.size(), f) != v.size()) exit(3);
  fclose(f);
  return v;
}

// Bytes on a line boundary between two guards.
struct Buffer {
  const char* name;
  std::vector<uint8_t> before, store;
  uint8_t* data;
  Buffer(const char* name, std::vector<uint8_t> bytes) : name(name), before(std::move(bytes)), store(before.size() + 2 * kGuard + 128, 0x5A) {
    data = (uint8_t*)(((uintptr_t)store.data() + kGuard + 127) & ~(uintptr_t)127);
    memcpy(data, before.data(), before.size());
  }
  bool guarded() const {
    for (const uint8_t& at : store)
      if ((&at < data || &at >= data + before.size()) && at != 0x5A) return false;
    return true;
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const uint32_t h_rows = (spk_expert_ring_slots() + kTopK - 1) / kTopK;
  const auto garbage = [](size_t bytes) { return std::vector<uint8_t>(bytes, 0xC5); };
  Buffer experts("experts", read("experts")), a("a", read("a")), norm("norm", read("norm")), groups("groups", read("groups"));
  Buffer state("state", std::vector<uint8_t>(4 * SPK_EXPERT_NEXT_BYTES + SPK_EXPERT_RING_BYTES));
  Buffer h("h", garbage((size_t)h_rows * kTopK * kMid * 2)), y("y", garbage((size_t)kRows * kTopK * kLat * 4)), out("out", garbage(kRows * kLat * 2));

  SpkExpertArgs args = {};
  args.experts.dev = experts.data, args.experts.bytes = experts.before.size(), args.experts.format = SPK_FMT_W25Q2;
  args.experts.n = kMid, args.experts.k = kLat, args.experts.stride_bytes = kRecord, args.experts.aux = 0x8777788878887888ull;
  args.a = a.data, args.groups = groups.data, args.h = h.data, args.y = y.data, args.out = out.data;
  args.latent_norm_weight = norm.data, args.eps = 1e-5f, args.clamp = 16.0f, args.rows = kRows, args.top_k = kTopK, args.chunk_rows = h_rows;

  SpkRt* rt = emu::runtime(atoi(argv[2]));
  free(rt->expert_next);
  rt->expert_next = state.data;
  emu::B.rng = atoi(argv[1]);
  emu::weights(experts.data, experts.before.size());
  const SpkStatus status = spk_k_w25_prefill(rt, &args);

  std::string outside;
  for (const Buffer* b : {&experts, &a, &norm, &groups, &state})
    if (memcmp(b->data, b->before.data(), b->before.size())) outside += std::string(" ") + b->name;
  for (const Buffer* b : {&experts, &a, &norm, &groups, &state, &h, &y, &out})
    if (!b->guarded()) outside += std::string(" ") + b->name + " guard";
  for (const Buffer* b : {&y, &out}) {
    FILE* f = fopen((std::string(argv[3]) + b->name).c_str(), "wb");
    if (!f || fwrite(b->data, 1, b->before.size(), f) != b->before.size() || fclose(f)) return 3;
  }
  printf("%d%s | %s | changed outside y, out and h:%s\n", (int)status, rt->err, launched.c_str(), outside.empty() ? " nothing" : outside.c_str());
}
