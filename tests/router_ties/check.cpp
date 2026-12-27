// Synthetic case 2, unpruned. Only expert ordering is under test.
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned kExperts = 512, kTop = 10, kGuard = 32;
constexpr unsigned kTied[] = {5, 13, 51, 61, 112, 125, 240, 251, 359, 504, 505, 509, 510, 511};
alignas(128) thread_local uint8_t shared_guard[4096];

// Frozen independently of the rank calculation. Each group is one little-endian ID.
constexpr uint8_t kExpected[] = {
    0x05, 0, 0, 0, 0x0d, 0, 0, 0, 0x33, 0, 0, 0, 0x3d, 0, 0, 0, 0x70, 0, 0, 0,
    0x7d, 0, 0, 0, 0xf0, 0, 0, 0, 0xfb, 0, 0, 0, 0x67, 1, 0, 0, 0xf8, 1, 0, 0};
constexpr uint8_t kReversed[] = {
    0xff, 1, 0, 0, 0xfe, 1, 0, 0, 0xfd, 1, 0, 0, 0xf9, 1, 0, 0, 0xf8, 1, 0, 0,
    0x67, 1, 0, 0, 0xfb, 0, 0, 0, 0xf0, 0, 0, 0, 0x7d, 0, 0, 0, 0x70, 0, 0, 0};
static_assert(sizeof kExpected == 4 * kTop && sizeof kReversed == sizeof kExpected);

void rank_expert(const uint8_t* scores, uint8_t* ids, bool reverse) {
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned rank = 0;
  for (unsigned other = 0; other < kExperts; ++other) {
    const bool precedes = reverse ? other > id : other < id;
    rank += scores[other] > scores[id] || (scores[other] == scores[id] && precedes);
  }
  if (rank < kTop) {
    for (unsigned i = 0; i < 4; ++i) ids[4 * rank + i] = uint8_t(id >> (8 * i));
  }
}

bool check(uint8_t fill, bool reverse) {
  uint8_t input[kGuard + kExperts + kGuard], output[kGuard + sizeof kExpected + kGuard];
  uint8_t* scores = input + kGuard;
  uint8_t* ids = output + kGuard;
  memset(input, 0xd3, sizeof input);
  memset(scores, 0, kExperts);
  for (unsigned id : kTied) scores[id] = 1;
  uint8_t before[sizeof input];
  memcpy(before, input, sizeof input);
  memset(output, 0xc7, sizeof output);
  memset(ids, fill, sizeof kExpected);

  emu::run_grid(kExperts / 32, 32, 0, [=] { rank_expert(scores, ids, reverse); });

  if (memcmp(before, input, sizeof input)) emu::stop("input or input guard changed");
  for (unsigned i = 0; i < kGuard; ++i) {
    if (output[i] != 0xc7 || ids[sizeof kExpected + i] != 0xc7) emu::stop("ID guard changed");
  }

  unsigned first = 0;
  while (first < sizeof kExpected && ids[first] == kExpected[first]) ++first;
  if (!reverse && first == sizeof kExpected) {
    printf("fill=0x%02x matched 40 bytes\n", unsigned(fill));
    return true;
  }
  if (reverse && first == 0 && kExpected[0] == 0x05 && ids[0] == 0xff &&
      memcmp(ids, kReversed, sizeof kReversed) == 0) {
    printf("fill=0x%02x rejected reverse at byte 0 (0x05 -> 0xff), all 40 bytes predicted\n",
           unsigned(fill));
    return true;
  }
  fprintf(stderr, "unexpected tie order (fill=0x%02x reverse=%d)\n", unsigned(fill), int(reverse));
  return false;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(shared_guard, sizeof shared_guard);
  for (uint8_t fill : {0x5a, 0xa5}) {
    if (!check(fill, false) || !check(fill, true)) return 1;
  }
}
