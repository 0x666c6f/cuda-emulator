// SPDX-License-Identifier: Apache-2.0
// The inputs of expert_ring.rs, a_pass_through_the_ring_meets_the_reference, by the test's own formulas, and what Sparkplug's
// CPU reference (sparkplug-core, reference/k06.rs) makes of them: every weight decoded to FP32, one product and one sum at a
// time, in column order. Also what is left if W2 reads the ring one place too early. Writes files into the current directory.
// Contains no code of a kernel or the emulator. Built and judged by check.py.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <thread>
#include <tuple>
#include <vector>

namespace {
constexpr uint32_t kMid = 4096, kLat = 768, kTopK = 10, kExperts = 8, kRows = 240, kRecord = 1769472, kChunk = 96, kThreads = 6;
constexpr uint32_t kSizes[kExperts] = {100, 1, 0, 9, 17, 0, 3, 97};
constexpr uint64_t kMask = 0x8777788878887888ull;
constexpr float kCode[4] = {-0x1.82cp+0f, -0x1.cfcp-2f, 0x1.cfcp-2f, 0x1.82cp+0f};
constexpr uint16_t kFill = 0xC5C5;  // what the probe leaves in h before the call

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
float from_half(const void* p) {
  _Float16 f;
  memcpy(&f, p, 2);
  return (float)f;
}
uint16_t brain(float v) {
  uint32_t b;
  memcpy(&b, &v, 4);
  return (uint16_t)((b + 0x7FFF + (b >> 16 & 1)) >> 16);
}
float from_brain(uint16_t v) {
  const uint32_t b = (uint32_t)v << 16;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
template <class T>
void save(const char* name, const std::vector<T>& v) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(v.data(), sizeof(T), v.size(), f) != v.size() || fclose(f)) exit(3);
}

struct Route {
  uint32_t expert, token, slot, chunk, row;  // row: its place in the chunk
  float weight;
};

// w25_matrix_decode: 16 bytes of codes and an FP16 scale for every 64 columns.
std::vector<float> decode(const uint8_t* codes, const uint8_t* scales, uint32_t rows, uint32_t cols) {
  std::vector<float> w((size_t)rows * cols);
  for (size_t i = 0; i < w.size(); i++) {
    const size_t g = i / 64, c = i % 64;
    w[i] = kCode[codes[16 * g + 2 * (c / 8) + c % 2] >> (c / 2 % 4 * 2) & 3] * from_half(scales + 2 * g);
  }
  return w;
}
float dot(const float* w, const float* x, uint32_t n) {
  float sum = 0;
  for (uint32_t i = 0; i < n; i++) sum += w[i] * x[i];
  return sum;
}
// clamped_relu2_f32 at a clamp of 16. tanh is FP64's, rounded, so that the bytes do not depend on a library's tanhf.
float relu2(float x) {
  const float c = 16.0f * (float)tanh((double)(x / 16.0f)), r = c > 0 ? c : 0;
  return r * r;
}
void rotate(float* x) {  // wht64_rotate
  for (uint32_t i = 0; i < 64; i++)
    if (kMask >> i & 1) x[i] = -x[i];
  for (uint32_t s = 1; s < 64; s *= 2)
    for (uint32_t i = 0; i < 64; i++) {
      if (i & s) continue;
      const float a = x[i], b = x[i + s];
      x[i] = a + b, x[i + s] = a - b;
    }
  for (uint32_t i = 0; i < 64; i++) x[i] /= 8.0f;
}
std::vector<uint16_t> reduce(const std::vector<float>& y, const std::vector<uint16_t>& norm) {  // the slots' sum, then rms_norm
  std::vector<uint16_t> out((size_t)kRows * kLat);
  for (uint32_t t = 0; t < kRows; t++) {
    float sum[kLat] = {}, squares = 0;
    for (uint32_t j = 0; j < kLat; j++) {
      for (uint32_t s = 0; s < kTopK; s++) sum[j] += y[((size_t)t * kTopK + s) * kLat + j];
      squares += sum[j] * sum[j];
    }
    const float r = 1.0f / sqrtf(squares / (float)kLat + 1e-5f);
    for (uint32_t j = 0; j < kLat; j++) out[(size_t)t * kLat + j] = brain(sum[j] * r * from_brain(norm[j]));
  }
  return out;
}
template <class F>
void parallel(size_t n, F f) {
  std::vector<std::thread> pool;
  for (uint32_t k = 0; k < kThreads; k++)
    pool.emplace_back([=] {
      for (size_t i = k; i < n; i += kThreads) f(i);
    });
  for (std::thread& t : pool) t.join();
}
}  // namespace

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
  for (uint32_t i = 0; i < kLat; i++) norm[i] = brain(0.8f + (float)(i % 7) * 0.05f);

  // Which rows chose an expert: every 97th, on from where the expert before ended. A row's slots fill in that order.
  std::vector<Route> routes;
  uint32_t used[kRows] = {}, at = 0;
  for (uint32_t e = 0; e < kExperts; e++)
    for (uint32_t left = kSizes[e]; left;) {
      at = (at + 97) % kRows;
      if (used[at] == kTopK) continue;
      routes.push_back({e, at, used[at]++, 0, 0, 0.02f + (float)(mix((uint64_t)e << 32 | at) % 300) * 1e-3f});
      left--;
    }
  std::sort(routes.begin(), routes.end(), [](const Route& x, const Route& y) {
    return std::tie(x.expert, x.token, x.slot) < std::tie(y.expert, y.token, y.slot);
  });

  // size | expert[limit] | count[limit] | token[slots] | slot[slots] | weight[slots]
  constexpr uint32_t limit = kExperts + kRows * kTopK / 16, slots = 32 * kExperts + kRows * kTopK;
  std::vector<uint32_t> groups(1 + 2 * limit + 3 * slots);
  std::vector<uint32_t> first;  // the first route of every chunk
  for (uint32_t e = 0, entry = 0; e < kExperts; e++) {
    if (!kSizes[e]) continue;
    groups[1 + groups[0]] = e, groups[1 + limit + groups[0]++] = kSizes[e];
    for (uint32_t j = 0; j < kSizes[e]; j++, entry++) {
      if (j % kChunk == 0) first.push_back(entry);
      Route& r = routes[entry];
      r.chunk = first.size() - 1, r.row = j % kChunk;
      const uint32_t to = 1 + 2 * limit + entry;
      groups[to] = r.token, groups[to + slots] = r.slot, memcpy(&groups[to + 2 * slots], &r.weight, 4);
    }
  }
  first.push_back(routes.size());

  std::vector<float> w1[kExperts], w2[kExperts];
  parallel(kExperts, [&](size_t e) {
    const uint8_t* const rec = records + e * kRecord;
    if (kSizes[e]) w1[e] = decode(rec, rec + 786432, kMid, kLat), w2[e] = decode(rec + 884736, rec + 1671168, kLat, kMid);
  });
  std::vector<float> h(routes.size() * kMid), y((size_t)kRows * kTopK * kLat), early = y;
  parallel(routes.size(), [&](size_t i) {
    const Route& r = routes[i];
    float x[kLat], *const mid = &h[i * kMid];
    for (uint32_t k = 0; k < kLat; k++) x[k] = from_half(&a[r.token * kLat + k]);
    for (uint32_t n = 0; n < kMid; n++) mid[n] = relu2(dot(&w1[r.expert][(size_t)n * kLat], x, kLat)) * 0.25f;
    for (uint32_t n = 0; n < kMid; n += 64) rotate(mid + n);
    for (uint32_t n = 0; n < kMid; n++) mid[n] = (float)(_Float16)mid[n];
  });
  const std::vector<float> untouched(kMid, from_half(&kFill));
  parallel(routes.size(), [&](size_t i) {
    const Route& r = routes[i];
    const size_t slot = ((size_t)r.token * kTopK + r.slot) * kLat;
    // One place too early: the row of the chunk before, or what was in the ring if that chunk is shorter.
    const float* wrong = &h[i * kMid];
    if (r.chunk) wrong = r.row < first[r.chunk] - first[r.chunk - 1] ? &h[(size_t)(first[r.chunk - 1] + r.row) * kMid] : untouched.data();
    for (uint32_t j = 0; j < kLat; j++) {
      const float* const w = &w2[r.expert][(size_t)j * kMid];
      y[slot + j] = dot(w, &h[i * kMid], kMid) * r.weight * 4.0f;
      early[slot + j] = dot(w, wrong, kMid) * r.weight * 4.0f;
    }
  });
  save("experts", experts), save("a", a), save("norm", norm), save("groups", groups);
  save("y", y), save("out", reduce(y, norm)), save("y_early", early), save("out_early", reduce(early, norm));
  printf("%zu routes in chunks of", routes.size());
  for (size_t c = 0; c + 1 < first.size(); c++) printf(" %u", first[c + 1] - first[c]);
  printf("\n");
}
