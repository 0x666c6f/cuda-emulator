// SPDX-License-Identifier: Apache-2.0
// Observe the launch arguments. No kernel body or runtime call executes.
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_emu.h>
#include "k06_experts.cuh"
#include "sparkplug_s2.h"
#include "geometry.inc"

namespace {
static_assert(SPK_EXPERT_NEXT_BYTES == 128 && SPK_EXPERT_RING_BYTES == 256);
alignas(128) uint32_t arena[256]; // guard, four queues, ring, guard
alignas(128) unsigned char slots[6][128];
alignas(128) int32_t groups[5000];
uint32_t log_words[6 + 3 * 14];
unsigned count, fault;
cudaStream_t streams[] = {reinterpret_cast<cudaStream_t>(slots[0]),
                          reinterpret_cast<cudaStream_t>(slots[1])};

uint32_t offset(const void* ptr) {
  uintptr_t d = uintptr_t(ptr) - uintptr_t(arena);
  if (d >= sizeof arena) abort();
  return d;
}
int cudaMemsetAsync(void* dst, int value, size_t n, cudaStream_t stream) {
  uint32_t d = offset(dst);
  if (n > sizeof arena - d || log_words[2]++ || (stream != streams[0] && stream != streams[1])) abort();
  log_words[3] = d;
  log_words[4] = n;
  log_words[5] = stream == streams[0] ? 1 : 2;
  memset(dst, value, n);
  return 0;
}
struct Tag { unsigned id; };
template<int Format, int Stage, int Batches>
constexpr Tag k_expert{unsigned(100 * Format + 10 * Batches + Stage)};
template<int Stage> constexpr Tag k_expert_mxfp4_gemm{unsigned(20 + Stage)};
constexpr Tag k_expert_reduce{30};

void record(Tag tag, unsigned grid, unsigned threads, unsigned bytes, const ExpP& p, float scale) {
  if (count >= 3) abort();
  uint32_t item[] = {tag.id, grid, threads, bytes, p.rows, p.n, p.k, p.maxg,
                     offset(p.next), offset(p.other), unsigned(p.clamp), unsigned(scale),
                     unsigned(p.off_codes), unsigned(p.off_scales)};
  memcpy(log_words + 6 + 14 * count++, item, sizeof item);
}
void alone(SpkRt*, Tag tag, unsigned grid, unsigned threads, unsigned bytes, const ExpP& p) {
  record(tag, grid, threads, bytes, p, 0);
}
void observe(SpkRt*, Tag tag, unsigned grid, unsigned threads, unsigned bytes, const ExpP& p, ClampP c) {
  record(tag, grid, threads, bytes, p, c.s);
}
void observe(SpkRt*, Tag tag, unsigned grid, unsigned threads, unsigned bytes, const RedP& p) {
  if (count >= 3) abort();
  uint32_t item[] = {tag.id, grid, threads, bytes, p.k_lat, p.top_k, p.skip_norm};
  memcpy(log_words + 6 + 14 * count++, item, sizeof item);
}
template<int F, int S> SpkStatus launch_line(SpkRt*, const ExpP&) { abort(); }
template<int S> SpkStatus launch_gemm(SpkRt*, const ExpP&) { abort(); }
bool xg_fits(const ExpP&, const ExpP&) { abort(); }
} // namespace

// Feed the pinned runtime functions a one-shot launch error. No CUDA runtime.
namespace {
enum cudaError_t { cudaSuccess, injected };
cudaError_t cudaGetLastError() {
  if (!fault || count != fault) return cudaSuccess;
  fault = 0;
  return injected;
}
const char* cudaGetErrorString(cudaError_t) { return "injected launch error"; }
SpkStatus trace_launch(SpkRt*, const char*) { abort(); }
} // namespace

bool spk_s2_takes(const SpkExpertArgs* a) {
  if (a->experts.format != SPK_FMT_MXFP4 || a->experts.aux) abort();
  return false;
}
SpkStatus spk_s2_experts(SpkRt*, const SpkExpertArgs*, uint32_t) { abort(); }
SpkStatus spk_columns_w2(SpkRt*, const SpkExpertArgs*, bool, bool) { abort(); }
SpkStatus spk_expert_ring(SpkRt*, const SpkExpertArgs*, void*) { abort(); }
bool spk_expert_batch_takes(const SpkExpertArgs*) { abort(); }
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { abort(); }
SpkStatus spk_expert_batch(SpkRt*, const SpkExpertArgs*) { abort(); }
SpkStatus spk_mxfp4_batch_w1(SpkRt*, const SpkExpertArgs*) { abort(); }

#undef spk_launch
#define spk_launch observe
#define spk_launch_alone alone
#include "dispatch.inc"

int main() {
  unsigned n, clamp, off, lane, capture;
  for (int i = 0; i < 32; ++i) {
    if (scanf("%u%u%u%u%u%u", &n, &clamp, &off, &lane, &capture, &fault) != 6 ||
        !n || n > 120 || off > 8 || lane > 1 || capture > 1 || fault > 2) abort();
    count = 0;
    memset(log_words, 0, sizeof log_words);
    memset(arena, 0xa5, sizeof arena);
    SpkRt rt{};
    rt.stream = streams[0];
    rt.side = streams[1];
    rt.lane = lane;
    rt.capturing = capture;
    rt.sm_count = 48;
    rt.expert_next = arena + 32;

    SpkExpertArgs a{};
    auto& w = a.experts;
    w.format = SPK_FMT_MXFP4;
    w.dev = slots[0] + off;
    w.n = 4096;
    w.k = 768;
    w.stride_bytes = 3342336;
    w.bytes = 12 * w.stride_bytes;
    w.sub_offsets[1] = 1572864;
    w.sub_offsets[2] = 1671168;
    w.sub_offsets[3] = 3244032;
    a.a = slots[1];
    a.h = slots[2];
    a.y = slots[3];
    a.out = slots[4];
    a.latent_norm_weight = slots[5];
    a.groups = groups;
    a.rows = a.chunk_rows = n;
    a.top_k = 10;
    a.eps = 1e-5f;
    a.clamp = clamp;
    log_words[0] = spk_k_mxfp4_moe(&rt, &a);
    log_words[1] = count;
    if (fwrite(log_words, sizeof log_words, 1, stdout) != 1 ||
        fwrite(arena, sizeof arena, 1, stdout) != 1) return 2;
  }
  return scanf("%u", &n) == EOF && !fflush(stdout) ? 0 : 3;
}
