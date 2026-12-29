// SPDX-License-Identifier: Apache-2.0
// __syncthreads_count and __syncthreads_and. Every thread's result is compared with a number that follows from the round and the width alone, and with a
// count of the inputs on the host. Synthetic CPU test: no device order or timing claim.
#include <stdlib.h>

#include "api.h"
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define CUDA_EMU_ENABLE_SYNCTHREADS_AND
#include "cuda_builtins.h"

namespace {
constexpr unsigned kMost = 1024, kBlocks = 2, kRounds = 6, kOps = 2;
const char* const kNames[kOps] = {"count", "and"};
uint16_t shared[kOps * kRounds * kMost + 2048];  // and 4096 bytes behind it

// Rounds: none, all, the first, the last, all but the last, none. A vote is a nonzero number of either sign, so neither its sign, its low byte nor its
// value may count.
int input(unsigned round, unsigned t, unsigned width) {
  constexpr int kNonzero[] = {-7, 1, 256, -1, 65536};
  const bool votes = round == 1 || (round == 2 && t == 0) || (round == 3 && t == width - 1) || (round == 4 && t != width - 1);
  return votes ? kNonzero[t % 5] : 0;
}
int expected(unsigned op, unsigned round, unsigned width) {
  const int counts[kRounds] = {0, int(width), 1, 1, int(width) - 1, 0};
  return op == 0 ? counts[round] : round == 1;
}

int votes[kOps][kBlocks][kRounds][kMost];
unsigned evaluated[kOps][kBlocks][kMost];

uint16_t word(unsigned row, unsigned b, unsigned t) { return uint16_t(row << 11 | b << 10 | t); }  // never 0xcdcd, which a block starts with
void publish(unsigned row) { shared[row * blockDim.x + threadIdx.x] = word(row, blockIdx.x, threadIdx.x); }
void all_published(unsigned row) {
  for (unsigned t = 0; t < blockDim.x; ++t)
    if (shared[row * blockDim.x + t] != word(row, blockIdx.x, t)) emu::stop("a write from before the vote is missing");
}

void kernel() {
  const unsigned b = blockIdx.x, t = threadIdx.x, width = blockDim.x;
  for (unsigned r = 0; r < kRounds; ++r) {
    publish(kOps * r);
    const int count = __syncthreads_count((++evaluated[0][b][t], input(r, t, width)));
    all_published(kOps * r);
    votes[0][b][r][t] = count;
    publish(kOps * r + 1);
    const int all = __syncthreads_and((++evaluated[1][b][t], input(r, t, width)));
    all_published(kOps * r + 1);
    votes[1][b][r][t] = all;
  }
}

bool launch(const char* order, unsigned width, unsigned& results) {
  memset(votes, 0xa5, sizeof votes);
  memset(evaluated, 0, sizeof evaluated);
  emu::run_grid(kBlocks, width, kOps * kRounds * width * sizeof(uint16_t), kernel);
  for (unsigned op = 0; op < kOps; ++op)
    for (unsigned b = 0; b < kBlocks; ++b) {
      for (unsigned r = 0; r < kRounds; ++r) {
        const int want = expected(op, r, width);
        unsigned nonzero = 0;
        for (unsigned t = 0; t < width; ++t) nonzero += input(r, t, width) != 0;
        if (want != (op == 0 ? int(nonzero) : int(nonzero == width))) {
          fprintf(stderr, "round %u of width %u has other inputs than declared\n", r, width);
          return false;
        }
        for (unsigned t = 0; t < width; ++t, ++results)
          if (votes[op][b][r][t] != want) {
            fprintf(stderr, "%s, width %u, %s: block %u round %u thread %u expected %d got %d\n", order, width, kNames[op], b, r, t, want,
                    votes[op][b][r][t]);
            return false;
          }
      }
      for (unsigned t = 0; t < width; ++t)
        if (evaluated[op][b][t] != kRounds) {
          fprintf(stderr, "%s, width %u, %s: thread %u evaluated its predicate %u times\n", order, width, kNames[op], t, evaluated[op][b][t]);
          return false;
        }
    }
  return true;
}

// The same two places in the source for every launch, one behind the other and with another width each time.
int values() {
  unsigned results = 0, launches = 0;
  for (const char* order : {"ascending", "descending", "interleaved:17"}) {
    if (setenv("CUDA_EMU_WARP_ORDER", order, 1)) return 2;
    for (const unsigned width : {32u, 96u, 1024u}) {
      if (!launch(order, width, results)) return 1;
      ++launches;
    }
  }
  printf("%u launches, %u block votes, %u thread results\n", launches, launches * kBlocks * kRounds * kOps, results);
  return 0;
}

// Votes of all three kinds at places of their own, directly behind each other and one inside the predicate of another.
int sites() {
  constexpr unsigned kWidth = 64, kTimes = 3, kPlaces = 7;
  static int got[kBlocks][kTimes][kWidth][kPlaces];
  memset(got, 0xa5, sizeof got);
  emu::run_grid(kBlocks, kWidth, 0, [] {
    const unsigned t = threadIdx.x;
    for (unsigned r = 0; r < kTimes; ++r) {
      int* out = got[blockIdx.x][r][t];
      out[0] = __syncthreads_count(t < 5 + r);
      out[1] = __syncthreads_count(t >= 5 + r);
      out[2] = __syncthreads_and(t < kWidth);
      out[3] = __syncthreads_and(t != 40 + r);
      out[4] = __syncthreads_or(t == 40 + r);
      out[5] = __syncthreads_count(__syncthreads_and(t < kWidth) && t < 7);
      out[6] = __syncthreads_or(__syncthreads_and(t != r));
    }
  });
  unsigned results = 0;
  for (unsigned b = 0; b < kBlocks; ++b)
    for (unsigned r = 0; r < kTimes; ++r) {
      const int want[kPlaces] = {int(5 + r), int(kWidth - 5 - r), 1, 0, 1, 7, 0};
      for (unsigned t = 0; t < kWidth; ++t)
        for (unsigned place = 0; place < kPlaces; ++place, ++results)
          if (got[b][r][t][place] != want[place]) {
            fprintf(stderr, "block %u round %u thread %u place %u expected %d got %d\n", b, r, t, place, want[place], got[b][r][t][place]);
            return 1;
          }
    }
  printf("%u thread results at %u places\n", results, kPlaces);
  return 0;
}

// Each function has a place in the source of its own.
typedef int (*Vote)(int);
struct Votes {
  const char* name;
  Vote one, two, other;
};
const Votes kVotes[] = {
    {"syncthreads_count_", [](int p) { return __syncthreads_count(p); }, [](int p) { return __syncthreads_count(p); },
     [](int p) { return __syncthreads_and(p); }},
    {"syncthreads_and_", [](int p) { return __syncthreads_and(p); }, [](int p) { return __syncthreads_and(p); },
     [](int p) { return __syncthreads_count(p); }},
};
Vote in_callback;

void misuse(const Votes& v, const char* how) {
  const auto is = [how](const char* name) { return !strcmp(how, name); };
  if (is("host")) {
    (void)v.one(1);
    return;
  }
  in_callback = v.one;
  emu::run_grid(1, 96, 0, [&] {
    if (is("callback")) {
      uint32_t word = 0;
      emu::warp_op([](emu::Lane* const*) { (void)in_callback(1); }, &word, 1);
      return;
    }
    if (is("early")) (void)v.one(1);  // a complete vote, and then thread 0 ends
    if (threadIdx.x == 0) {
      if (is("partial") || is("early")) return;
      if (is("split")) return void(v.two(1));
      if (is("other")) return void(v.other(1));
      if (is("or")) return void(__syncthreads_or(1));
      if (is("plain")) {
        __syncthreads();
        return;
      }
    }
    (void)v.one(1);
  });
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  if (argc != 2) return 2;
  if (!strcmp(argv[1], "values")) return values();
  if (!strcmp(argv[1], "sites")) return sites();
  for (const Votes& v : kVotes)
    if (!strncmp(argv[1], v.name, strlen(v.name))) misuse(v, argv[1] + strlen(v.name));
  return 3;  // a misuse that came back
}
