// SPDX-License-Identifier: Apache-2.0
// The inputs of the first pass of expert_ring.rs, a_pass_through_the_ring_has_the_bits_of_one_that_keeps_everything, by the
// test's own formulas, and what both of its calls must leave. Writes them as files into the current directory. Contains no
// code of a kernel or the emulator: the routes come from tests/k07_ring/reference.cpp, the normalization from
// tests/k06_line/reference.cpp. Built and judged by check.py.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <thread>
#include <tuple>
#include <vector>

#include "../k06_line/reference.h"
#include "../k07_ring/reference.h"

namespace {
constexpr uint32_t kMid = 4096, kLat = 768, kTopK = 10, kExperts = 64, kRows = 256, kRecord = 1769472;
constexpr uint32_t kChunk = 96, kPlaces = 24, kRoom = (kPlaces * kChunk + kTopK - 1) / kTopK;  // rows of h with a ring: 231
constexpr uint32_t kSizes[] = {1, 96, 97, 0, 8, 49, 200, 3, 192, 193};
constexpr uint64_t kMask = 0x8777788878887888ull;
constexpr uint16_t kFill = 0xC5C5;  // what h, y and out hold before a call

thread_local float largest = 0;

uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
uint16_t half(float v) {
  const _Float16 f = (_Float16)v;
  uint16_t b;
  memcpy(&b, &f, 2);
  return b;
}
template <class T>
void save(const char* name, const std::vector<T>& v) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(v.data(), sizeof(T), v.size(), f) != v.size() || fclose(f)) exit(3);
}

struct Route {
  uint32_t expert, token, slot, place;  // place: its row of the ring
  float weight;
};
}  // namespace

// In place of the C library's, for reference.cpp: the device's tanhf below 0.6, from the constants in common.cuh at a clamp
// of one. Every step is exact in 113 bits and then rounded once. From 0.6 on the device takes approximate instructions, whose
// bits are not known here.
extern "C" float tanhf(float u) noexcept {
  largest = std::max(largest, u);
  if (!(u >= 0 && u < 0x1.333334p-1f)) exit(4);
  using Q = _Float128;
  const float z = (float)((Q)u * u);
  float t = (float)((Q)z * 0x1.01e104p-6f + -0x1.ac795cp-5f);
  t = (float)((Q)t * z + 0x1.10b282p-3f);
  t = (float)((Q)t * z + -0x1.5553dap-2f);
  t = (float)((Q)t * z);
  return (float)((Q)t * u + u);
}

int main() {
  std::vector<uint64_t> experts((size_t)kExperts * kRecord / 8);
  for (size_t i = 0; i < experts.size(); i++) experts[i] = mix(i);
  uint8_t* const records = (uint8_t*)experts.data();
  for (uint32_t e = 0; e < kExperts; e++)
    for (uint32_t lo : {786432u, 1671168u})
      for (uint32_t j = 0; j < 49152; j++) {
        const uint64_t r = mix(e * 7000003ull + lo + j);
        const uint16_t scale = half((0.01f + (float)(r % 1000) * 6e-5f) * (r & 0x1000 ? -1.0f : 1.0f));
        memcpy(records + (size_t)e * kRecord + lo + 2 * j, &scale, 2);
      }
  std::vector<uint16_t> a(kRows * kLat), norm(kLat);
  for (uint32_t i = 0; i < a.size(); i++) a[i] = half(((float)(mix(313 + i) % 4001) / 1000.0f - 2.0f) * ldexpf(1.0f, 2 - (int)(mix(77 + i) % 18)));
  for (uint32_t i = 0; i < kLat; i++) {
    const float v = 0.8f + (float)(i % 7) * 0.05f;
    uint32_t b;
    memcpy(&b, &v, 4);
    norm[i] = (uint16_t)((b + 0x7FFF + (b >> 16 & 1)) >> 16);  // no tie carries into the exponent here
  }

  // Which rows chose an expert: every 97th, on from where the expert before ended. A row's slots fill in that order.
  std::vector<Route> routes;
  uint32_t used[kRows] = {}, at = 0;
  for (uint32_t e = 0; e < 10; e++)
    for (uint32_t left = kSizes[e]; left;) {
      at = (at + 97) % kRows;
      if (used[at] == kTopK) continue;
      routes.push_back({e, at, used[at]++, 0, 0.02f + (float)(mix((uint64_t)e << 32 | at) % 300) * 1e-3f});
      left--;
    }
  std::sort(routes.begin(), routes.end(), [](const Route& x, const Route& y) {
     return std::tie(x.expert, x.token, x.slot) < std::tie(y.expert, y.token, y.slot);
   });

  // size | expert[limit] | count[limit] | token[slots] | slot[slots] | weight[slots]
  constexpr uint32_t limit = kExperts + kRows * kTopK / 16, slots = 32 * kExperts + kRows * kTopK;
  std::vector<uint32_t> groups(1 + 2 * limit + 3 * slots);
  uint32_t entry = 0, chunks = 0;
  for (uint32_t e = 0; e < 10; e++) {
    if (!kSizes[e]) continue;
    groups[1 + groups[0]] = e, groups[1 + limit + groups[0]++] = kSizes[e];
    for (uint32_t j = 0; j < kSizes[e]; j++, entry++) {
      Route& r = routes[entry];
      r.place = (chunks + j / kChunk) % kPlaces * kChunk + j % kChunk;
      const uint32_t to = 1 + 2 * limit + entry;
      groups[to] = r.token, groups[to + slots] = r.slot, memcpy(&groups[to + 2 * slots], &r.weight, 4);
    }
    chunks += (kSizes[e] + kChunk - 1) / kChunk;
  }
  if (chunks > kPlaces) return 5;  // no place has a second tenant in this pass

  // h_whole: a slot a route. h_ring: a row of a chunk's place a route. y: zero in a slot without a route.
  std::vector<uint16_t> h_whole((size_t)kRows * kTopK * kMid, kFill), h_ring((size_t)kRoom * kTopK * kMid, kFill), out(kRows * kLat);
  std::vector<float> y((size_t)kRows * kTopK * kLat);
  constexpr uint32_t kThreads = 6;
  Terms terms[kThreads];
  float most[kThreads];
  std::vector<std::thread> pool;
  for (uint32_t n = 0; n < kThreads; n++)
    pool.emplace_back([&, n] {
      for (size_t i = n; i < routes.size(); i += kThreads) {
        const Route& r = routes[i];
        const size_t slot = r.token * kTopK + r.slot;
        uint16_t* const h = &h_whole[slot * kMid];
        ring_reference(records + (size_t)r.expert * kRecord, &a[r.token * kLat], kMask, 16.0f, r.weight, h, &y[slot * kLat], &terms[n]);
        memcpy(&h_ring[(size_t)r.place * kMid], h, kMid * 2);
      }
      most[n] = largest;
    });
  for (std::thread& t : pool) t.join();
  Open open;
  for (uint32_t t = 0; t < kRows; t++) reference_norm(&y[(size_t)t * kTopK * kLat], kTopK, norm.data(), 1e-5f, &out[t * kLat], &open);
  for (uint16_t v : out)
    if ((v & 0x7F80) == 0x7F80) return 6;

  save("experts", experts), save("a", a), save("norm", norm), save("groups", groups);
  save("h_whole", h_whole), save("h_ring", h_ring), save("y", y), save("out", out);
  uint64_t order = 0;
  for (const Terms& t : terms) order += t.order;
  printf("%zu routes in %u chunks | largest tanhf argument %.3f | open: %llu of %zu tensor sums, %llu of %zu norms\n", routes.size(), chunks,
         *std::max_element(most, most + kThreads), (unsigned long long)order,
          routes.size() * 2 * kMid * kLat / 16, (unsigned long long)open.norm, out.size());
}
