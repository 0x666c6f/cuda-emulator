// SPDX-License-Identifier: Apache-2.0
// The ring kernel of the engine, once: `launch BLOCKS_AT_ONCE LIMIT SEED PAUSE_EVERY PAUSE_LENGTH`. It prints a digest of y, and what check.py asks for beside it.
#include "ring.h"  // made by check.py: host.h, the functions of the engine's headers, and the kernel

#include <chrono>
#include <vector>

namespace {
alignas(16) thread_local uint32_t smem[(kStage + 2 + 2 * 65) + 1024];  // `extern __shared__` in the kernel, and the 4,096 bytes behind it
uint64_t digest(const void* p, size_t bytes) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes / 4; i++) h = (h ^ ((const uint32_t*)p)[i]) * 1099511628211ull;
  return h;
}
constexpr uint32_t kExperts = 49, kTokens = 240, kTop = 10, kBlocks = 48;
constexpr uint32_t kUsed = 7;  // records of bytes. The experts take them in turn
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  const uint32_t together = atoi(argv[1]);
  const uint64_t limit = strtoull(argv[2], nullptr, 10);
  // Experts as the engine's own test has them: every code, and FP16 scales of both signs over three binades.
  const uint64_t w1 = kCodes, s1 = kScales, s2 = (uint64_t)kLat * (kMid / 64u) * 2u, record = w1 + s1 + w1 + s2;
  std::vector<uint64_t> rec(kUsed * record / 8);
  for (uint32_t e = 0; e < kUsed; e++) {
    uint8_t* const at = (uint8_t*)rec.data() + e * record;
    for (uint64_t i = 0; i < record / 8; i++) ((uint64_t*)at)[i] = hash(e * record / 8 + i);
    for (const auto& [from, to] : {std::pair<uint64_t, uint64_t>{w1, w1 + s1}, {w1 + s1 + w1, record}})
      for (uint64_t j = 0; j < (to - from) / 2; j++) {
        const uint64_t h = hash(e * 7000003ull + from + j);
        ((uint16_t*)(at + from))[j] = f32_to_f16((0.01f + (h % 1000) * 6e-5f) * (h & 0x1000 ? -1.0f : 1.0f));
      }
  }
  std::vector<uint16_t> a((size_t)kTokens * kLat);
  for (size_t i = 0; i < a.size(); i++) a[i] = f32_to_f16(((hash(313 + i) % 4001) / 1000.0f - 2.0f) * ldexpf(1.0f, 2 - int(hash(77 + i) % 18)));

  // One to eight routes for most experts, so that there are more than two laps of the ring. One has two chunks.
  std::vector<int32_t> expert, count, token, slot;
  std::vector<float> weight;
  std::vector<uint32_t> used(kTokens);
  uint32_t at = 0, chunks = 0;
  for (uint32_t e = 0; e < kExperts; e++) {
    const uint32_t n = e == 5 ? 97 : 1 + hash(e) % 8;
    expert.push_back(e % kUsed);
    count.push_back(n);
    chunks += (n + kChunk - 1) / kChunk;
    for (uint32_t left = n; left;) {
      at = (at + 97) % kTokens;
      if (used[at] == kTop) continue;
      token.push_back(at);
      slot.push_back(used[at]++);
      weight.push_back(0.02f + (hash((uint64_t)e << 32 | at) % 300) * 1e-3f);
      left--;
    }
  }
  const int32_t size = kExperts;
  constexpr size_t kGuard = 4096;
  std::vector<uint16_t> h((size_t)kRing * kChunk * kMid + kGuard, 0x5A5A);
  std::vector<uint64_t> y_words(((size_t)kTokens * kTop * kLat + kGuard) / 2, 0xC5C5C5C5C5C5C5C5ull);
  float* const y = (float*)y_words.data();
  const size_t y_size = (size_t)kTokens * kTop * kLat;
  RingState st = {};
  RingP p = {};
  p.rec = (const uint8_t*)rec.data(), p.stride = record, p.a = a.data(), p.h = h.data(), p.y = y;
  p.g_size = &size, p.g_expert = expert.data(), p.g_count = count.data(), p.g_token = token.data(), p.g_slot = slot.data(), p.g_weight = weight.data();
  p.st = &st, p.wht_mask = 0x9669699669969669ull, p.clamp = 16.0f;
  p.rows = kTokens, p.top_k = kTop, p.slots = token.size(), p.n_experts = kUsed, p.maxg = kExperts;

  const auto region = [] { emu::shared_region(smem, sizeof smem); };
  region();
  emu::B.rng = strtoull(argv[3], nullptr, 10);
  emu::blocks_together(together, region, limit);
  pause_seed = hash(emu::B.rng), pause_every = atoi(argv[4]), pause_length = atoi(argv[5]);
  const auto start = std::chrono::steady_clock::now();
  emu::run_grid(kBlocks, kThreads, 4u * (kStage + 2u + 2u * (p.maxg + 1u)), [&] {
    k_expert_ring(p);
  });
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  uint32_t absent = 0, guards = 0, state = 0, bad = 0;
  for (size_t i = 0; i < y_size; i += kLat) absent += ((uint32_t*)y)[i] == kAbsent;
  for (size_t i = 0; i < y_size; i++) bad += ((uint32_t*)y)[i] != kAbsent && ((uint32_t*)y)[i] != 0xC5C5C5C5u && !isfinite(y[i]);
  for (size_t i = 0; i < kGuard; i++) guards += h[(size_t)kRing * kChunk * kMid + i] != 0x5A5A || ((uint32_t*)y)[y_size + i] != 0xC5C5C5C5u;
  for (size_t i = 0; i < sizeof st / 4; i++) state += ((uint32_t*)&st)[i] != 0;
  printf("y %016llx absent %u bad %u guards %u state %u routes %zu chunks %u barriers %llu\n", (unsigned long long)digest(y, y_size * 4), absent, bad, guards, state,
         token.size(), chunks, (unsigned long long)barriers);
  fprintf(stderr, "%llu pauses, %.1f s\n", (unsigned long long)pauses, seconds);
}
