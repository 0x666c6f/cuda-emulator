// SPDX-License-Identifier: Apache-2.0
// Tests distinct __syncwarp call sites and explicit barrier loop-round tracking.
#include "api.h"
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

#include <string>

namespace {
alignas(128) uint8_t shared[4096];

int values() {
  uint32_t buf[64] = {};
  for (uint64_t seed : {1ull, 7ull, 42ull}) {
    emu::B.rng = seed;
    emu::run_grid(2, 64, 0, [&] {
      const uint32_t t = threadIdx.x;
      for (uint64_t r = 0; r < 3; ++r) {
        buf[t] = uint32_t((r + 1) * 100 + t);
        static char wsite;
        emu::syncwarp_round_impl(&wsite, r);
        if (buf[t ^ 1] != uint32_t((r + 1) * 100 + (t ^ 1))) emu::stop("syncwarp_round value");
        static char bsite;
        emu::syncthreads_round_impl(&bsite, r);
        if (buf[t ^ 33] != uint32_t((r + 1) * 100 + (t ^ 33))) emu::stop("syncthreads_round value");
        static char osite;
        const int v = emu::syncthreads_or_round_impl(&osite, t == 63 && r == 1, r);
        if (v != (r == 1 ? 1 : 0)) emu::stop("syncthreads_or_round value");
      }
      if (t < 32) {
        __syncwarp();
      } else {
        __syncwarp();
      }
    });
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return 2;
  const std::string mode = argv[1];
  if (mode == "values") return values();
  if (mode == "syncwarp_sites") {
    emu::run_grid(1, 32, 0, [] {
      if (threadIdx.x < 16) __syncwarp();
      else __syncwarp();
    });
    return 2;
  }
  if (mode == "syncwarp_round") {
    emu::run_grid(1, 32, 0, [] {
      static char site;
      for (uint64_t r = 0; r < 2; ++r) {
        if (threadIdx.x < 16 && r == 0) continue;
        emu::syncwarp_round_impl(&site, r);
      }
    });
    return 2;
  }
  if (mode == "syncthreads_round") {
    emu::run_grid(1, 64, 0, [] {
      static char site;
      for (uint64_t r = 0; r < 2; ++r) {
        if (threadIdx.x < 32 && r == 0) continue;
        emu::syncthreads_round_impl(&site, r);
      }
    });
    return 2;
  }
  if (mode == "syncwarp_host") {
    static char site;
    emu::warp_sync(&site);
    return 2;
  }
  if (mode == "syncthreads_round_host") {
    static char site;
    emu::block_sync_round(&site, 0);
    return 2;
  }
  if (mode == "syncthreads_or_round_host") {
    static char site;
    (void)emu::block_sync_or_round(&site, 1, 0);
    return 2;
  }
  if (mode == "syncthreads_or_round_mismatch") {
    emu::run_grid(1, 64, 0, [] {
      static char site;
      (void)emu::block_sync_or_round(&site, 1, threadIdx.x < 32 ? 0 : 1);
    });
    return 2;
  }
  if (mode == "syncthreads_round_mixed") {
    emu::run_grid(1, 64, 0, [] {
      static char site;
      if (threadIdx.x < 32) emu::block_sync(&site);
      else emu::block_sync_round(&site, 0);
    });
    return 2;
  }
  return 2;
}
