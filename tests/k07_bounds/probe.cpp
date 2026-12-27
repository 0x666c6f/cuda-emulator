// SPDX-License-Identifier: Apache-2.0
// K07 excerpts come from the caller's checkout at build time. See NOTICE.
#include <algorithm>
#include <array>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "types.inc"

namespace {
using std::max;
using std::min;

void require(bool ok, const char* what, unsigned stage, unsigned index) {
  if (!ok) {
    fprintf(stderr, "W%u %s at %u\n", stage, what, index);
    exit(1);
  }
}

// Literal, half-open route intervals in first-appearance order.
struct Chunk {
  unsigned group, expert, number, begin, end, batches;
};
constexpr Chunk w1[] = {
    {0, 3, 0, 0, 96, 12}, {0, 3, 1, 96, 120, 3}, {1, 0, 0, 120, 121, 1},
    {2, 11, 0, 121, 130, 2}, {3, 7, 0, 130, 147, 3},
};
constexpr Chunk w2[] = {
    {0, 3, 0, 0, 48, 6}, {0, 3, 1, 48, 96, 6}, {0, 3, 2, 96, 120, 3},
    {1, 0, 0, 120, 121, 1}, {2, 11, 0, 121, 130, 2}, {3, 7, 0, 130, 147, 3},
};
constexpr uint32_t prefixes[2][10] = {
    {0, 0, 22, 120, 33, 121, 44, 130, 55, 147},
    {0, 0, 3, 120, 4, 121, 5, 130, 6, 147},
};

struct Overread {
  unsigned item, group, route, entry;
};

template <int Stage, bool Inclusive>
void probe() {
  using X = typename XgPlan<Stage>::X;
  constexpr uint32_t TPW = XgPlan<Stage>::TPW;
  constexpr unsigned repeats = Stage == 1 ? 11 : 1;
  static_assert(kXgW == 24 && X::Rows == (Stage == 1 ? 96 : 48));
  const int32_t groups = 4, experts[] = {3, 0, 11, 7}, counts[] = {120, 1, 9, 17};
  int32_t token[147], slot[147];
  for (int t = 0; t < 120; ++t) {
    token[t] = t;
    slot[t] = t % 3;
  }
  token[120] = 40;
  slot[120] = 9;
  for (int i = 0; i < 9; ++i) {
    token[121 + i] = 10 + 11 * i;
    slot[121 + i] = 4 + i % 2;
  }
  for (int i = 0; i < 17; ++i) {
    token[130 + i] = 2 + 6 * i;
    slot[130 + i] = 6 + i % 3;
  }
  ExpP p{};
  p.g_size = &groups;
  p.g_expert = experts;
  p.g_count = counts;
  p.g_token = token;
  p.g_slot = slot;
  p.n = Stage == 1 ? 4096 : 768;
  p.n_experts = p.maxg = 12;
  p.rows = 120;
  p.top_k = 10;
  p.slots = 1200;

  constexpr uint32_t guard = 0xdeadbeef;
  std::array<uint32_t, 28> storage;  // 13 pairs, plus one guard on either side.
  storage.fill(guard);
  uint32_t* pre = storage.data() + 1;
  const uint32_t tid = 0;
#include "prefix.inc"
  for (unsigned i = 0; i < storage.size(); ++i) {
    const auto want = i >= 1 && i <= 10 ? prefixes[Stage - 1][i - 1] : guard;
    require(storage[i] == want, "prefix or guard word", Stage, i);
  }

  unsigned reads = 0, inactive = 0;
  for (uint32_t item = 0; item < total; ++item) {
#include "item.inc"
    const auto& want = Stage == 1 ? w1[item / repeats] : w2[item];
    require(gi == want.group && e == want.expert && chunk == want.number && sub == item % repeats &&
                ent0 == want.begin && cnt == want.end - want.begin && nb_live == want.batches,
            "chunk mismatch", Stage, item);
    bool seen[X::Rows]{};
    auto observe = [&](unsigned r) {
      if (ent0 + r >= want.end) throw Overread{item, gi, r, ent0 + r};
      require(!seen[r], "duplicate read", Stage, item);
      seen[r] = true;
      ++reads;
    };
    for (unsigned warp = 0; warp < 24; ++warp) {
      bool on[X::Rows / kXgW]{};
      if constexpr (Inclusive) {
#include "inclusive.inc"
      } else {
#include "route.inc"
      }
      for (unsigned j = 0; j < X::Rows / 24; ++j) {
        const unsigned r = warp + 24 * j;
        const bool active = want.begin + r < want.end;
        require(seen[r] == active && on[j] == active, "route mask", Stage, item);
        inactive += !active;
      }
    }
  }
  require(!Inclusive, "inclusive guard escaped", Stage, total);
  require(reads == (Stage == 1 ? 1617u : 147u) && inactive == (Stage == 1 ? 3663u : 141u),
          "route totals", Stage, total);
  printf("W%d items=%u entries=%u reads=%u inactive=%u guard_words=18\n", Stage, total, pre[9], reads, inactive);
}

template <int Stage>
void check() {
  probe<Stage, false>();
  try {
    probe<Stage, true>();
  } catch (Overread bad) {
    require(bad.item == (Stage == 1 ? 11u : 2u) && bad.group == 0 && bad.route == 24 && bad.entry == 120,
            "unexpected first overread", Stage, bad.item);
    printf("W%d inclusive rejected item=%u group=%u r=%u entry=%u\n",
           Stage, bad.item, bad.group, bad.route, bad.entry);
  }
}
}  // namespace

int main() {
  check<1>();
  check<2>();
}
