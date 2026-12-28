// SPDX-License-Identifier: Apache-2.0
// 64 lanes, each with one cp.async in flight at the same time and with legal stores near and to its own source.
#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

namespace {
constexpr uint32_t kLanes = 64, kSlot = 64, kBytes = kLanes * kSlot, kFrom = 16, kTo = 32;
constexpr uint32_t kFaulty = 37;  // warp 1, lane 5: 8 bytes, no store
constexpr uint8_t kFill = 0xc7;   // not the 0xa5 of a copy in flight

alignas(16) uint8_t source[kBytes];
alignas(128) uint8_t target[kBytes + 4096];
uint8_t want_source[kBytes], want_target[kBytes];

enum Store { kNone, kLeft, kRight, kLast };  // kLast is after the wait, the two beside the source are before it
uint32_t width(uint32_t lane) { return 4u << (lane % 3); }
Store store(uint32_t lane) { return Store(lane / 3 % 4); }
uint32_t offset(uint32_t lane) {
  return store(lane) == kLeft ? kFrom - 1 : store(lane) == kRight ? kFrom + width(lane) : kFrom + width(lane) - 1;
}
// At one offset, all lanes differ. In one lane, all offsets differ.
uint8_t input(uint32_t lane, uint32_t i) { return uint8_t(lane * 5 + i * 17 + 1); }
uint8_t stored(uint32_t lane) { return uint8_t(~input(lane, offset(lane))); }

// `faulty` copies from the slot of the lane before it. It is kLanes for none.
void kernel(uint32_t faulty) {
  const uint32_t lane = threadIdx.x;
  uint8_t *from = source + lane * kSlot, *to = target + lane * kSlot;
  memset(to, kFill, kSlot);
  emu::copy_async(to + kTo, from + kFrom - (lane == faulty ? kSlot : 0), width(lane));
  emu::copies_commit();
  __syncthreads();  // now every lane has its copy in flight
  if (emu::B.cur->copies.size() != 1) emu::stop("a copy is not in flight");
  if (store(lane) == kLeft || store(lane) == kRight) from[offset(lane)] = stored(lane);
  emu::copies_wait<0>();
  if (!emu::B.cur->copies.empty()) emu::stop("a copy is still in flight");
  if (store(lane) == kLast) from[offset(lane)] = stored(lane);
}

// The bytes of both buffers that differ from the declared ones, and the first of them. The target follows the source.
uint32_t wrong_bytes(uint64_t seed, uint32_t faulty, uint32_t* first) {
  for (uint32_t i = 0; i < kBytes; ++i) source[i] = want_source[i] = input(i / kSlot, i % kSlot);
  memset(want_target, kFill, kBytes);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    if (store(lane) != kNone) want_source[lane * kSlot + offset(lane)] = stored(lane);
    for (uint32_t i = 0; i < width(lane); ++i) want_target[lane * kSlot + kTo + i] = input(lane, kFrom + i);
  }
  emu::B.rng = seed;
  emu::run_grid(1, kLanes, kBytes, [faulty] { kernel(faulty); });
#ifdef CUDA_EMU_SHARED_RACES
  if (emu::global_accesses_checked() != 64 + 46) emu::stop("not 64 reads by the copies and 46 stores");
#endif
  uint32_t wrong = 0;
  for (uint32_t i = 0; i < 2 * kBytes; ++i) {
    const bool same = i < kBytes ? source[i] == want_source[i] : target[i - kBytes] == want_target[i - kBytes];
    if (!same && wrong++ == 0) *first = i;
  }
  return wrong;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(target, sizeof target);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(source, sizeof source);
#endif
  for (uint64_t seed : {1, 2, 3}) {
    uint32_t first = 0, wrong = wrong_bytes(seed, kLanes, &first);
    if (wrong) {
      fprintf(stderr, "seed %u: %u wrong bytes, the first at %u\n", unsigned(seed), wrong, first);
      return 1;
    }
    wrong = wrong_bytes(seed, kFaulty, &first);
    if (wrong != 8 || first != kBytes + kFaulty * kSlot + kTo) {
      fprintf(stderr, "seed %u: not the declared fault, %u wrong bytes, the first at %u\n", unsigned(seed), wrong, first);
      return 1;
    }
    printf("seed %u: 64 lanes, 8192 bytes match; rejected a copy from another lane's slot, 8 bytes wrong\n", unsigned(seed));
  }
}
