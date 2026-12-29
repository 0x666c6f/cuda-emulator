// SPDX-License-Identifier: Apache-2.0
// Where only some lanes of a warp count: __activemask(), the histogram that a kernel makes with it and __match_any_sync, and ldmatrix with two matrices.
#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ENABLE_ACTIVEMASK
#define CUDA_EMU_ENABLE_MATCH_SYNC
#define CUDA_EMU_ENABLE_REDUCE_SYNC
#include "cuda_builtins.h"
#include "integer.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

#include "../atomics_fence/cases.h"

// As in a device compilation of nvcc. falsify.py has a build that gives another one, and host code, which has none.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 1210
#error "kernel code under #ifdef __CUDA_ARCH__ would be left out"
#endif

namespace {
#define T threadIdx.x
#define LANE (T % 32)
constexpr uint32_t kAll = 0xFFFFFFFFu;
alignas(128) uint8_t region[16384];
#define S32 ((uint32_t*)region)
volatile uint32_t sink;

void same(uint32_t got, uint32_t want) {
  if (got != want) emu::stop("another value");
}
uint32_t mixed(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x45D9F3Bu;
  x = (x ^ (x >> 16)) * 0x45D9F3Bu;
  return x ^ (x >> 16);
}

// The lanes of this warp that a loop over `length` items still has at item i, of 64 threads.
uint32_t left(uint32_t i, uint32_t length) {
  uint32_t mask = 0;
  for (uint32_t t = 0; t < 32; t++) mask |= uint32_t(i - LANE + t < length) << t;
  return mask;
}
uint32_t length, bins;
void k_loop() {
  for (uint32_t i = T; i < length; i += 64) same(__activemask(), left(i, length));
}
// A leader for each value of a round adds how many lanes have it. S32[bin] is held to a plain count.
void k_histogram() {
  for (uint32_t i = T; i < bins; i += 64) S32[i] = 0;
  __syncthreads();
  for (uint32_t i = T; i < length; i += 64) {
    const uint32_t bin = mixed(i) % bins, peers = __match_any_sync(__activemask(), bin);
    uint32_t plain = 0;
    for (uint32_t t = 0; t < 32; t++) {
      const uint32_t other = i - LANE + t;
      plain |= uint32_t(other < length && mixed(other) % bins == bin) << t;
    }
    same(peers, plain);
    if (LANE == uint32_t(__ffs(int(peers))) - 1u) atomicAdd(&S32[bin], uint32_t(__popc(peers)));
  }
  __syncthreads();
  for (uint32_t b = T; b < bins; b += 64) {
    uint32_t want = 0;
    for (uint32_t i = 0; i < length; i++) want += mixed(i) % bins == b;
    same(S32[b], want);
  }
}

#define ROWS (region + 1024 * (T / 32))
uint32_t item(uint32_t row, uint32_t word) { return mixed(row * 4 + word + 1000 * (T / 32)); }
void fill() {
  for (uint32_t w = 0; w < 4; w++) ((uint32_t*)ROWS)[4 * LANE + w] = item(LANE, w);
  __syncthreads();
}
struct Case {
  const char* name;
  const char* error;
  void (*kernel)();
};
#ifdef CUDA_EMU_SHARED_RACES
const char* const kRace = "a data race in shared memory";
#else
const char* const kRace = nullptr;
#endif
const char kRow[] = "ldmatrix: a row is outside shared memory or not aligned";
const Case kCases[] = {
    {"all lanes", nullptr, [] { same(__activemask(), kAll); }},
    {"two places", nullptr, [] { if (LANE % 3) same(__activemask(), ~0x49249249u); else same(__activemask(), 0x49249249u); }},
    {"lanes that have ended", nullptr, [] { if (LANE > 6) same(__activemask(), ~127u); }},
    {"lanes at the block barrier", nullptr, [] { if (LANE > 6) same(__activemask(), ~127u); __syncthreads(); same(__activemask(), kAll); }},
    {"lanes that come later", nullptr, [] {
      if (LANE < 16) for (uint32_t i = 0; i < 5; i++) __reduce_add_sync(0xFFFFu, i);
      if (LANE > 28) for (uint32_t i = 0; i < 9; i++) __match_any_sync(1u << LANE, i);
      same(__activemask(), kAll);
    }},
    {"before a shuffle of the warp", nullptr, [] { uint32_t m = 0; if (LANE < 16) m = __activemask(); same(__shfl_xor_sync(kAll, m, 16), LANE < 16 ? 0u : 0xFFFFu); }},
    {"one lane", nullptr, [] { if (LANE == 11) same(__activemask(), 1u << 11); }},
    {"the mask given to a match and a sum", nullptr, [] { if (LANE & 5) { const uint32_t m = __activemask(); same(__reduce_add_sync(m, 1u), 24); same(__match_any_sync(m, 1.5f), m); } }},
    {"no order of memory", kRace, [] { if (!T) S32[0] = 7; __activemask(); if (T == 1) sink = S32[0]; }},

    {"two matrices", nullptr, [] {
      fill();
      uint32_t r[2];
      emu::ldmatrix_x2(r, ROWS + 16 * LANE);
      same(r[0], item(LANE / 4, LANE % 4)), same(r[1], item(8 + LANE / 4, LANE % 4));
    }},
    {"rows in another order", nullptr, [] {
      fill();
      uint32_t r[2];
      emu::ldmatrix_x2(r, ROWS + 16 * (31 - 2 * (LANE % 16)));
      same(r[0], item(31 - 2 * (LANE / 4), LANE % 4)), same(r[1], item(15 - 2 * (LANE / 4), LANE % 4));
    }},
    {"addresses of the other lanes that are none", nullptr, [] {
      fill();
      uint32_t r[2];
      emu::ldmatrix_x2(r, LANE < 16 ? ROWS + 16 * LANE : (const uint8_t*)uintptr_t(LANE));
      same(r[1], item(8 + LANE / 4, LANE % 4));
    }},
    {"a row that is not aligned", kRow, [] { uint32_t r[2]; emu::ldmatrix_x2(r, region + 16 * LANE + (LANE == 15 ? 4 : 0)); }},
    {"a row outside", kRow, [] { uint32_t r[2]; emu::ldmatrix_x2(r, region + (LANE == 8 ? 8192 : 0)); }},
    {"two matrices and four", "the lanes of a warp are at different instructions", [] { uint32_t r[4]; if (LANE < 16) emu::ldmatrix_x2(r, region); else emu::ldmatrix_x4(r, region); }},
    {"a row stored by another lane, then read", kRace, [] { S32[4 * (T ^ 1)] = 1; uint32_t r[2]; if (T < 32) emu::ldmatrix_x2(r, region + 16 * T), sink = r[0]; }},
    {"a row read, then stored by another lane", kRace, [] { uint32_t r[2]; if (T < 32) { emu::ldmatrix_x2(r, region + 16 * T); if (LANE == 3) S32[4 * 14] = 1; } }},
    {"the row of a lane that gives none, stored", nullptr, [] { uint32_t r[2]; if (T < 32) { emu::ldmatrix_x2(r, region + 16 * T); if (LANE == 3) S32[4 * 16] = 1; } }},
};
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  for (const char* order : {"legacy", "ascending", "descending", "interleaved:3"}) {
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    for (const Case& c : kCases) one(std::string(c.name) + ", " + order, c.error, [&] { emu::run_grid(1, 64, 8192, c.kernel); });
    for (uint32_t n : {1u, 31u, 33u, 64u, 95u, 200u, 1021u, 4096u}) {
      length = n;
      one("a loop of " + std::to_string(n) + ", " + order, nullptr, [] { emu::run_grid(1, 64, 8192, k_loop); });
      for (uint32_t b : {1u, 3u, 40u, 2048u}) {
        bins = b;
        one("a histogram of " + std::to_string(n) + " in " + std::to_string(b) + ", " + order, nullptr, [] { emu::run_grid(1, 64, 8192, k_histogram); });
      }
    }
  }
  one("__activemask on the host", "__activemask outside a running lane", [] { __activemask(); });
  one("ldmatrix on the host", "a warp instruction outside a running lane", [] { uint32_t r[2]; emu::ldmatrix_x2(r, nullptr); });
  return told();
}
