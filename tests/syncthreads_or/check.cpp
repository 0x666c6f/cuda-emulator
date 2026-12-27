#include "api.h"
#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR
#include "cuda_builtins.h"

namespace {
constexpr unsigned kWidth = 128, kRounds = 7;
constexpr int expected[kRounds] = {0, 1, 1, 1, 1, 0, 1};
uint8_t shared[kRounds * kWidth + 4096];

int input(unsigned round, unsigned t, unsigned width) {
  switch (round) {
    case 1: return 1;
    case 2: return t == 0 ? -7 : 0;
    case 3: return t == width / 2 ? 2 : 0;
    case 4: return t == width - 1 ? 1 : 0;
    case 6: return t == width - 1 ? -1 : 0;
    default: return 0;
  }
}

bool launch(unsigned width, uint64_t seed, unsigned& first) {
  int votes[2][kRounds][kWidth];
  memset(votes, 0xa5, sizeof votes);
  unsigned visits[2][kWidth] = {};
  first = width;
  emu::B.rng = seed;
  emu::run_grid(2, width, kRounds * width, [&] {
    const unsigned t = threadIdx.x, b = blockIdx.x;
    if (first == width) first = t;
    for (unsigned r = 0; r < kRounds; ++r) {
      // Block one starts with all false too, directly after a true vote.
      uint8_t* row = shared + r * width;
      row[t] = uint8_t(t + b + r);
      int vote = __syncthreads_or((++visits[b][t], input(r, t, width)));
      for (unsigned j = 0; j < width; ++j)
        if (row[j] != uint8_t(j + b + r)) emu::stop("missing pre-vote write");
      votes[b][r][t] = vote;
    }
  });
  for (unsigned b = 0; b < 2; ++b) {
    for (unsigned r = 0; r < kRounds; ++r)
      for (unsigned t = 0; t < width; ++t)
        if (votes[b][r][t] != expected[r]) {
          fprintf(stderr, "block %u round %u thread %u expected %d got %d\n", b, r, t, expected[r], votes[b][r][t]);
          return false;
        }
    for (unsigned t = 0; t < width; ++t)
      if (visits[b][t] != kRounds) return false;
  }
  return first < width;
}

int values() {
  unsigned fixed, first;
  if (!launch(kWidth, 0, fixed)) return 1;
  bool varied = false;
  for (uint64_t seed : {1ull, 0x13579bdfull, 0xd1ceba5eull, 0x123456789abcdef0ull}) {
    if (!launch(kWidth, seed, first)) return 1;
    varied |= first != fixed;
  }
  if (!varied || !launch(32, 1, first) || !launch(kWidth, 0, first) || first != fixed) return 1;
  puts("7 launches, 14 blocks, 98 votes, 11200 thread results");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return 2;
  const char* mode = argv[1];
  if (!strcmp(mode, "values")) return values();
  if (!strcmp(mode, "syncthreads_or_host")) return __syncthreads_or(1);
  emu::run_grid(1, kWidth, 0, [mode] {
    if (!strcmp(mode, "syncthreads_or_callback")) {
      uint32_t word = 0;
      emu::warp_op([](emu::Lane* const*) { (void)__syncthreads_or(1); }, &word, 1);
      return;
    }
    if (threadIdx.x == 0) {
      if (!strcmp(mode, "syncthreads_or_partial")) return;
      if (!strcmp(mode, "syncthreads_or_split")) {
        (void)__syncthreads_or(0);
        return;
      }
      if (!strcmp(mode, "syncthreads_or_mixed")) {
        __syncthreads();
        return;
      }
    }
    (void)__syncthreads_or(1);
  });
  return 2;
}
