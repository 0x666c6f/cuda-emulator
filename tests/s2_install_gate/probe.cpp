// SPDX-License-Identifier: Apache-2.0 AND MIT
// MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
#include <array>
#include <cstdio>
#include <cstring>

#include "sparkplug_s2.h"
#include "k08_s2.cuh"

namespace {
using s2::kOverRows;
static_assert(kOverRows == 1674 && sizeof(SpkS2Stats) == 24);

// Shrink only the copy geometry. Three 16-byte records have five W1 bytes each.
constexpr uint32_t n = 3, codes = 3, kPlane = 5, record = 16;
constexpr int cudaMemcpyDeviceToDevice = 3;
using Weights = std::array<uint8_t, 64>;  // eight guard bytes on either side
using Image = std::array<uint8_t, 15>;

struct Recorder {
  Weights weights;
  Image planes;
  int stream = 42;
  unsigned copies = 0, syncs = 0;

  SpkStatus cudaMemcpy2DAsync(void* dst, size_t pitch, const void* src, size_t stride,
                              size_t width, size_t height, int direction, int queue) {
    ++copies;
    if (copies != 1 || syncs || dst != weights.data() + 11 || pitch != 16 ||
        src != planes.data() || stride != 5 || width != 5 || height != 3 ||
        direction != cudaMemcpyDeviceToDevice || queue != 42) return SPK_E_CUDA;
    for (size_t i = 0; i < height; ++i)
      std::memcpy(static_cast<uint8_t*>(dst) + i * pitch,
                  static_cast<const uint8_t*>(src) + i * stride, width);
    return SPK_OK;
  }

  SpkStatus cudaStreamSynchronize(int queue) {
    ++syncs;
    return copies == 1 && syncs == 1 && queue == 42 ? SPK_OK : SPK_E_CUDA;
  }

#define SPK_CUDA(rt, call) do { if ((call) != SPK_OK) return SPK_E_CUDA; } while (0)
  SpkStatus original(const SpkWeight* w, void* image, uint32_t install,
                     const uint32_t* count, SpkS2Stats* out) {
    auto* rt = this;
#include "tail.inc"

  SpkStatus mutant(const SpkWeight* w, void* image, uint32_t install,
                   const uint32_t* count, SpkS2Stats* out) {
    auto* rt = this;
#include "boundary.inc"
#undef SPK_CUDA
};

struct Case {
  const char* name;
  uint32_t count[4], install;
  SpkS2Stats expected;
  unsigned calls;
};

// Counts are synthetic. Total W1 far exceeds capacity even for accepted rows.
constexpr Case cases[] = {
    {"above",   {1901, 237, 1675, 0}, 1, {3, 1901, 237, 1675, 0, 0}, 0},
    {"at",      {1901, 237, 1674, 0}, 1, {3, 1901, 237, 1674, 0, 1}, 1},
    {"below",   {1901, 237, 1673, 0}, 1, {3, 1901, 237, 1673, 0, 1}, 1},
    {"changed", {1901, 237, 1673, 7}, 1, {3, 1901, 237, 1673, 7, 0}, 0},
    {"off",     {1901, 237, 1673, 0}, 0, {3, 1901, 237, 1673, 0, 1}, 0},
};

bool check(const Case& c, bool mutate) {
  Recorder r{};
  for (size_t i = 0; i < r.weights.size(); ++i) r.weights[i] = i;
  for (size_t i = 0; i < r.planes.size(); ++i) r.planes[i] = 0x80 + i;
  const Image before = r.planes;
  Weights want = r.weights;
  SpkWeight w{};
  w.dev = r.weights.data() + 8;
  SpkS2Stats stats;
  std::memset(&stats, 0xa5, sizeof stats);
  const auto run = mutate ? &Recorder::mutant : &Recorder::original;
  const auto status = (r.*run)(&w, r.planes.data(), c.install, c.count, &stats);

  // The mutant must disagree with the original only at equality, in exactly these fields.
  const bool red = mutate && c.count[2] == 1674;
  SpkS2Stats expected = c.expected;
  if (red) expected.usable = 0;
  const unsigned calls = red ? 0 : c.calls;
  if (calls) {
    size_t i = 0;
    for (size_t offset : {11u, 27u, 43u})
      for (size_t j = 0; j < 5; ++j) want[offset + j] = before[i++];
  }
  const bool ok = status == SPK_OK && !std::memcmp(&stats, &expected, sizeof stats) &&
                  r.copies == calls && r.syncs == calls && r.weights == want && r.planes == before;
  std::printf("%s %s status=%d stats=%u,%u,%u,%u,%u,%u copy=%u sync=%u %s\n",
              mutate ? "mutant" : "original", c.name, status, stats.experts, stats.w1_far,
              stats.w2_far, stats.most_w1_far, stats.changed, stats.usable, r.copies, r.syncs,
              !ok ? "FAIL" : red ? "predicted-rejection" : "PASS");
  return ok;
}
}  // namespace

int main() {
  bool ok = true;
  for (bool mutate : {false, true})
    for (const auto& c : cases) ok &= check(c, mutate);
  return ok ? 0 : 1;
}
