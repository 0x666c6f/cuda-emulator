// SPDX-License-Identifier: Apache-2.0
#include "api.h"
#include "cuda_builtins.h"

namespace {
alignas(128) uint8_t shared[4096 + 256];
uint32_t* const words = reinterpret_cast<uint32_t*>(shared);

void check(bool value) {
  if (!value) emu::stop("barrier fixture value mismatch");
}

void values() {
  // All named lanes must see all participating writes before proceeding.
  // Nonparticipants do not rendezvous and can finish independently.
  for (uint64_t seed : {0ull, 1ull, 17ull, 0x123456789abull}) {
    emu::B.rng = seed;
    emu::run_grid(2, 64, 256, [] {
      const uint32_t t = threadIdx.x, l = t & 31u;
      for (uint32_t r = 0; r < 3; ++r) {
        words[t] = r * 100 + t;
        __syncwarp();
        check(words[t ^ 1] == r * 100 + (t ^ 1));
        __syncwarp(0xffffffffu);
        check(emu::B.cur->lane.in[1] == r + 1 && emu::B.cur->lane.in[2] == 0);
        __syncthreads();
        check(emu::B.cur->lane.in[1] == 2 * r + 1 && emu::B.cur->lane.in[2] == 0);
        check(words[t ^ 32] == r * 100 + (t ^ 32));
        __syncthreads();
      }
      // The same source site must maintain two independent group generations.
      const uint32_t mask = l < 16 ? 0x0000ffffu : 0xffff0000u;
      for (uint32_t r = 0; r < (l < 16 ? 4u : 2u); ++r) {
        words[t] = r * 100 + t;
        __syncwarp(mask);
        check(emu::B.cur->lane.in[1] == r + 1 && emu::B.cur->lane.in[2] == 0);
        check(words[t ^ 1] == r * 100 + (t ^ 1));
        __syncwarp(mask);
      }
    });
    emu::run_grid(1, 32, 256, [] {
      const uint32_t lane = threadIdx.x;
      // A waits for lane 1, which must first finish B with lane 2.
      // Distinct masks overlap across time, but there is no dependency cycle.
      if (lane == 1 || lane == 2) {
        words[lane] = lane + 10;
        __syncwarp(6u);  // B: lanes 1,2.
        check(words[lane == 1 ? 2 : 1] == (lane == 1 ? 12u : 11u));
        __syncwarp(6u);  // Complete reads before lane 1 enters A.
      }
      if (lane < 2) {
        words[lane] = lane + 20;
        __syncwarp(3u);  // A: lanes 0,1.
        check(words[lane ^ 1] == (lane ^ 1) + 20u);
      }
      // A single named lane can rendezvous independently.
      if (lane == 31) __syncwarp(1u << 31);
    });
  }
}

void negative(const char* mode) {
  if (!strcmp(mode, "warp_host")) {
    __syncwarp();
    return;
  }
  if (!strcmp(mode, "guard_block_host")) {
    __syncthreads();
    return;
  }
  if (!strcmp(mode, "warp_generation") || !strcmp(mode, "block_generation")) {
    // Fault injection in the CPU scheduler only. The first caller has yielded
    // before the second runs. Change one saved generation, leaving the site,
    // mask, state, and participation intact. Do not depend on lane order.
    emu::Fiber* first = nullptr;
    const bool warp = !strcmp(mode, "warp_generation");
    emu::run_grid(1, 32, 0, [&] {
      if (warp && threadIdx.x >= 2) return;
      if (!first)
        first = emu::B.cur;
      else if (first->lane.in[1] == 1)
        first->lane.in[1] = 0;
      if (warp)
        __syncwarp(3u);
      else
        __syncthreads();
    });
    return;
  }
  emu::run_grid(1, 64, 256, [mode] {
    const uint32_t lane = threadIdx.x & 31u;
    if (!strcmp(mode, "warp_nonmember")) {
      __syncwarp(1u);
    } else if (!strcmp(mode, "warp_zero")) {
      __syncwarp(0u);
    } else if (!strcmp(mode, "warp_missing")) {
      if (lane == 0) return;
      __syncwarp();
    } else if (!strcmp(mode, "warp_split")) {
      if (lane == 0)
        __syncwarp();
      else
        __syncwarp();
    } else if (!strcmp(mode, "warp_masks")) {
      if (lane >= 3) return;
      const uint32_t masks[] = {3, 6, 5};
      __syncwarp(masks[lane]); // cyclic disagreement at one source site.
    } else if (!strcmp(mode, "warp_loop")) {
      for (uint32_t r = 0; r < (lane == 0 ? 1u : 2u); ++r) __syncwarp();
    } else if (!strcmp(mode, "warp_block")) {
      if (lane == 0)
        __syncthreads();
      else
        __syncwarp();
    } else if (!strcmp(mode, "warp_exchange")) {
      if (lane == 0)
        (void)__shfl_xor_sync(0xffffffffu, lane, 1u);
      else
        __syncwarp();
    } else if (!strcmp(mode, "legacy_warp")) {
      (void)emu::warp_op(emu::sync_warp, nullptr, 0);
    } else if (!strcmp(mode, "legacy_block")) {
      // The old inline block_sync did not record an arrival/generation.
      static char old_site;
      emu::B.cur->barrier = &old_site;
      emu::yield(emu::BLOCK);
    } else if (!strcmp(mode, "block_split")) {
      if (threadIdx.x == 0)
        __syncthreads();
      else
        __syncthreads();
    } else if (!strcmp(mode, "block_missing")) {
      if (threadIdx.x != 0) __syncthreads();
    } else if (!strcmp(mode, "block_loop")) {
      for (uint32_t round = 0; round < (threadIdx.x == 0 ? 1u : 2u); ++round)
        __syncthreads();
    } else if (!strcmp(mode, "scratch_before")) {
      emu::scratch_store(words + threadIdx.x, lane);
      __syncwarp(lane < 16 ? 0x0000ffffu : 0xffff0000u);
    } else if (!strcmp(mode, "scratch_after")) {
      __syncwarp(lane < 16 ? 0x0000ffffu : 0xffff0000u);
      emu::scratch_store(words + threadIdx.x, lane);
    } else {
      emu::stop("unknown barrier fixture");
    }
  });
}
} // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return 2;
  if (!strcmp(argv[1], "values")) {
    values();
    puts("barrier values: 12 blocks across 4 seeds, full masks, partial groups, overlapping groups, singleton mask");
    return 0;
  }
  negative(argv[1]);
  return 3;
}
