// SPDX-License-Identifier: Apache-2.0
// The first state of the generator that orders lanes and warps. Each mode is a process of its own: what counts is what a
// thread does before its first call of the emulator.
//
//   check default | seed | thread
#include "cuda_emu.h"

#ifdef GENERATOR_THREADS
#include <thread>
#endif

namespace {
constexpr uint64_t kDefault = 0x9E3779B97F4A7C15ull;
thread_local uint8_t shared[8192];
thread_local std::vector<uint32_t> ran;

// By hand from the scheduler's description, not its code: two draws give a warp's first lane and its odd step.
std::vector<uint32_t> expected(uint64_t& state) {
  uint32_t drawn[2];
  for (uint32_t& d : drawn) {
    state ^= state << 13, state ^= state >> 7, state ^= state << 17;
    d = (uint32_t)(state >> 32);
  }
  std::vector<uint32_t> lanes;
  for (uint32_t i = 0; i < 32; i++) lanes.push_back((drawn[0] % 32 + i * (drawn[1] % 16 * 2 + 1)) % 32);
  return lanes;
}

bool is(bool right, const char* what) {
  printf("%s %s\n", right ? "ok" : "WRONG", what);
  return right;
}

std::vector<uint32_t> launch() {
  ran.clear();
  emu::run_grid(1, 32, 64, [] { ran.push_back(emu::B.cur->tid.x); });
  return ran;
}

// Two launches of one warp from `state`, the one that the generator has to be in.
bool launches(uint64_t state) {
  emu::shared_region(shared, sizeof shared);
  bool right = is(emu::B.rng == state, "the first call leaves the generator alone");
  std::vector<uint32_t> ascending;
  for (uint32_t i = 0; i < 32; i++) ascending.push_back(i);
  for (int i = 0; i < 2; i++) {
    const std::vector<uint32_t> want = expected(state), got = launch();
    right &= is(got == want && got != ascending && emu::B.rng == state, "the lanes run in the order of this state");
  }
  return right;
}

bool by_default() {
  const bool first = is(emu::B.rng == kDefault, "the default state is there before the first call");
  uint64_t state = kDefault;
  const std::vector<uint32_t> lanes = expected(state);
  const bool frozen = is(lanes[0] == 14 && lanes[1] == 1 && lanes[2] == 20 && state == 0x64F0EEB9026E6076ull, "the default order is 14, 1, 20 ...");
  return launches(kDefault) & first & frozen;
}

bool by_seed() {
  emu::B.rng = 1;  // before anything else of the emulator
  if (!launches(1)) return false;
  emu::B.rng = 1;
  const std::vector<uint32_t> again = launch();
  emu::B.rng = 2;
  const std::vector<uint32_t> other = launch();
  uint64_t one = 1, two = 2;
  return is(again == expected(one), "the same seed gives the same order again") & is(other == expected(two) && other != again, "another seed gives another");
}
}  // namespace

int main(int argc, char** argv) {
  const char* mode = argc == 2 ? argv[1] : "";
  if (!strcmp(mode, "default")) return !by_default();
  if (!strcmp(mode, "seed")) return !by_seed();
#ifdef GENERATOR_THREADS
  if (!strcmp(mode, "thread")) {  // each thread has a generator of its own
    bool right[2] = {};
    emu::B.rng = 3;
    std::thread([&] { right[0] = by_default(); }).join();
    std::thread([&] { right[1] = by_seed(); }).join();
    return !(right[0] & right[1] & launches(3));
  }
#endif
  return 2;
}
