// SPDX-License-Identifier: Apache-2.0
// The votes of two host threads at the same places in the source: each thread's own launch has its own votes. And predicates that are no int.
//
// The two take turns, and hand over in the middle of a vote: some lanes of one have voted when the other one begins. Only the thread whose turn it is
// runs, so nothing here is a data race, and what goes wrong with a state that both use is the same number every time. The votes of Shared below have
// such a state. They are right when the turns are between the votes, and wrong when they are inside. The scheduler's own state is of each host thread.
// Synthetic CPU test: no device or timing claim.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#define CUDA_EMU_ENABLE_SYNCTHREADS_COUNT
#define CUDA_EMU_ENABLE_SYNCTHREADS_AND
#define CUDA_EMU_ENABLE_ANY_SYNC
#define CUDA_EMU_ENABLE_ALL_SYNC
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr uint32_t kLaunches = 40, kBlocks = 2, kRounds = 4, kMost = 128, kPlaces = 6, kAll = 0xFFFFFFFF;
constexpr uint32_t kWidth[2] = {128, 64};
const char* const kNames[kPlaces] = {"count", "and", "or", "any", "all", "ballot"};
alignas(128) thread_local uint8_t region[4096];  // no shared memory, only the bytes behind it
#define T threadIdx.x

/* ---- turns ------------------------------------------------------------------------------------------------------------------------------- */

std::mutex lock;
std::condition_variable changed;
uint32_t turn = 0;
// Of the thread whose turn it is.
bool inside[2], gone[2];
uint32_t turns, met;
void wait_for_turn(uint32_t host) {
  std::unique_lock<std::mutex> held(lock);
  changed.wait(held, [&] { return turn == host; });
}
void give_turn(uint32_t host) {
  std::lock_guard<std::mutex> held(lock);
  turn = host;
  changed.notify_all();
}
void hand_over(uint32_t host) {
  ++turns;
  met += inside[1 - host];
  if (gone[1 - host]) return;
  give_turn(1 - host);
  wait_for_turn(host);
}
void leave(uint32_t host) {
  gone[host] = true;
  give_turn(1 - host);
}

/* ---- the votes ----------------------------------------------------------------------------------------------------------------------------- */

struct Real {
  static int count(int p) { return __syncthreads_count(p); }
  static int conjunction(int p) { return __syncthreads_and(p); }
  static int disjunction(int p) { return __syncthreads_or(p); }
};
// The same, but the state is one for all host threads. A state of its own for each N.
#define SHARED_VOTE(published)                \
  ([](int vote) -> int {                      \
    static uint32_t arrived = 0;              \
    static int pending = 0, result = 0;       \
    pending += (vote != 0);                   \
    if (++arrived == blockDim.x) {            \
      result = (published);                   \
      arrived = pending = 0;                  \
    }                                         \
    emu::block_sync(&result);                 \
    return result;                            \
  }(p))
template <int N>
struct Shared {
  static int count(int p) { return SHARED_VOTE(pending); }
  static int conjunction(int p) { return SHARED_VOTE(pending == int(blockDim.x)); }
  static int disjunction(int p) { return SHARED_VOTE(pending != 0); }
};

/* ---- two hosts -------------------------------------------------------------------------------------------------------------------------------- */

// Who votes yes: all, the first warp, one thread, nobody. In turn, and the two hosts are never at the same one.
bool votes_yes(uint32_t host, uint32_t launch, uint32_t b, uint32_t r, uint32_t t) {
  const uint32_t kind = (r + launch + host + b) % 4, one = (11 * launch + 5 * b + 3 * host) % kWidth[host];
  return kind == 0 || (kind == 1 && t < 32) || (kind == 2 && t == one);
}
uint32_t expected(uint32_t host, uint32_t launch, uint32_t b, uint32_t r, uint32_t t, uint32_t place) {
  const uint32_t kind = (r + launch + host + b) % 4, warp = t / 32, one = (11 * launch + 5 * b + 3 * host) % kWidth[host];
  const bool here = kind == 0 || (kind == 1 && warp == 0);  // the whole warp says yes
  const bool its_one = kind == 2 && warp == one / 32;
  switch (place) {
    case 0: return kind == 0 ? kWidth[host] : kind == 1 ? 32u : kind == 2 ? 1u : 0u;
    case 1: return kind == 0;
    case 2: return kind != 3;
    case 3: return here || its_one;
    case 4: return here;
    default: return here ? kAll : its_one ? 1u << one % 32 : 0u;
  }
}

struct Host {
  uint32_t id, launch, arrivals, hand_over_at;  // hands over before that arrival at each vote
  uint32_t got[kBlocks][kRounds][kMost][kPlaces];
  uint32_t words, unlike;
  std::string first;
};
Host hosts[2];

void arrive(Host& h) {
  if (h.arrivals++ % blockDim.x == h.hand_over_at) hand_over(h.id);
}
// Behind each vote all lanes meet, so none is at the next one before all have the answer.
template <class Votes>
void kernel(Host& h) {
  constexpr int kNonzero[] = {-7, 1, 256, -1, 65536};
  const uint32_t b = blockIdx.x, t = T;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const int p = votes_yes(h.id, h.launch, b, r, t) ? kNonzero[(t + r) % 5] : 0;
    uint32_t* const out = h.got[b][r][t];
    arrive(h), out[0] = uint32_t(Votes::count(p));
    __syncthreads();
    arrive(h), out[1] = uint32_t(Votes::conjunction(p));
    __syncthreads();
    arrive(h), out[2] = uint32_t(Votes::disjunction(p));
    __syncthreads();
    arrive(h), out[3] = uint32_t(__any_sync(kAll, p));
    __syncthreads();
    arrive(h), out[4] = uint32_t(__all_sync(kAll, p));
    __syncthreads();
    arrive(h), out[5] = __ballot_sync(kAll, p != 0);
    __syncthreads();
  }
}
template <class Votes>
void run_host(Host& h) {
  wait_for_turn(h.id);
  emu::shared_region(region, sizeof region);
  for (h.launch = 0; h.launch < kLaunches; ++h.launch) {
    inside[h.id] = true;
    emu::run_grid(kBlocks, kWidth[h.id], 0, [&h] { kernel<Votes>(h); });
    inside[h.id] = false;
    for (uint32_t b = 0; b < kBlocks; ++b)
      for (uint32_t r = 0; r < kRounds; ++r)
        for (uint32_t t = 0; t < kWidth[h.id]; ++t)
          for (uint32_t place = 0; place < kPlaces; ++place) {
            const uint32_t is = h.got[b][r][t][place], want = expected(h.id, h.launch, b, r, t, place);
            ++h.words;
            if (is == want) continue;
            if (!h.unlike++)
              h.first = ", first in launch " + std::to_string(h.launch) + " block " + std::to_string(b) + " round " + std::to_string(r) + " thread " +
                        std::to_string(t) + ", " + kNames[place] + ": " + std::to_string(is) + ", not " + std::to_string(want);
          }
  }
  leave(h.id);
}
// Whether both hosts have as many unlike words as declared.
template <class Votes>
bool two_hosts(const char* what, bool turns_inside, uint32_t unlike_0, uint32_t unlike_1) {
  turn = 0;
  turns = met = 0;
  for (uint32_t i = 0; i < 2; ++i) {
    inside[i] = gone[i] = false;
    hosts[i].id = i;
    hosts[i].arrivals = hosts[i].words = hosts[i].unlike = 0;
    hosts[i].hand_over_at = turns_inside ? kWidth[i] / 2 + 16 : 0;  // in the middle of a warp, or before the first lane
    hosts[i].first.clear();
    memset(hosts[i].got, 0xa5, sizeof hosts[i].got);
  }
  std::thread first([] { run_host<Votes>(hosts[0]); }), second([] { run_host<Votes>(hosts[1]); });
  first.join();
  second.join();
  for (const Host& h : hosts) printf("%s, host %u: %u words, %u unlike%s\n", what, h.id, h.words, h.unlike, h.first.c_str());
  printf("%s: %u turns, the other one inside a launch at %u\n", what, turns, met);
  constexpr uint32_t kTurns = 2 * kLaunches * kBlocks * kRounds * kPlaces;
  return hosts[0].unlike == unlike_0 && hosts[1].unlike == unlike_1 && turns == kTurns && met == kTurns - 1;  // at the first turn the second has not begun
}

/* ---- predicates that are no int: they are converted, and what is 0 then is a no --------------------------------------------------------------------- */

constexpr uint32_t kLanes = 64, kWitnesses = 5;
// Volatile, so that the compiler does not see the number that the conversion changes.
const volatile float half = 0.5f, minus = -0.75f, more = 1.5f;
const volatile long long high = 1LL << 32, higher = (1LL << 32) + 2;
const char* const kWitness[kWitnesses] = {"0.5f", "-0.75f", "1LL << 32", "1.5f", "(1LL << 32) + 2"};
uint32_t answers[kWitnesses][kLanes][5];
int types() {
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, kLanes, 0, [] {
    const auto all_five = [](uint32_t witness, auto value) {
      uint32_t* const out = answers[witness][T];
      out[0] = uint32_t(__syncthreads_count(value));
      out[1] = uint32_t(__syncthreads_and(value));
      out[2] = uint32_t(__syncthreads_or(value));
      out[3] = uint32_t(__any_sync(kAll, value));
      out[4] = uint32_t(__all_sync(kAll, value));
    };
    all_five(0, half);
    all_five(1, minus);
    all_five(2, high);
    all_five(3, more);
    all_five(4, higher);
  });
  uint32_t words = 0, unlike = 0;
  std::string first;
  for (uint32_t witness = 0; witness < kWitnesses; ++witness)
    for (uint32_t t = 0; t < kLanes; ++t)
      for (uint32_t place = 0; place < 5; ++place) {
        const uint32_t is = answers[witness][t][place], want = witness < 3 ? 0u : place == 0 ? kLanes : 1u;
        ++words;
        if (is != want && !unlike++)
          first = std::string(", first for ") + kWitness[witness] + " thread " + std::to_string(t) + ", " + kNames[place] + ": " + std::to_string(is) + ", not " +
                  std::to_string(want);
      }
  printf("types: %u words, %u unlike%s\n", words, unlike, first.c_str());
  return unlike != 0;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2 || setenv("CUDA_EMU_WARP_ORDER", "ascending", 1) || unsetenv("CUDA_EMU_BLOCK_ORDER")) return 2;
  if (!strcmp(argv[1], "types")) return types();
  if (strcmp(argv[1], "hosts")) return 2;
  bool ok = two_hosts<Real>("the votes", true, 0, 0);
  ok &= two_hosts<Shared<0>>("shared state, turns between the votes", false, 0, 0);
  ok &= two_hosts<Shared<1>>("shared state, turns inside the votes", true, 71680, 35840);
  return !ok;
}
