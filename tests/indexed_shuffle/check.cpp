// Indexed warp shuffles in which each lane names its own source lane, compared with frozen bytes.
#define CUDA_EMU_SHFL_SYNC
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned kMaps = 4, kLanes = 64, kMapBytes = 4 * kLanes, kBytes = kMaps * kMapBytes;

// Map 2: a source within the warp for each lane, with repeats and both ends of the warp.
constexpr uint8_t kArbitrary[kLanes] = {
    17, 3,  3,  31, 0, 22, 9,  14, 28, 17, 5, 0,  31, 12, 26, 7,   // warp 0
    1,  19, 30, 3,  24, 8, 15, 22, 11, 0,  29, 6, 20, 17, 2,  13,  //
    9,  30, 14, 14, 2, 27, 31, 0,  6,  21, 9, 18, 25, 3,  0,  11,  // warp 1
    29, 16, 31, 7,  23, 9, 4,  12, 28, 1,  14, 19, 10, 5, 26, 31};

// Received words, frozen as literals. Thread t sends 0xc0804000 + t * 0x01010101,
// so that each of the 256 sent bytes occurs once.
constexpr uint32_t kExpected[kMaps][kLanes] = {
    {0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u,
     0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u,
     0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u,
     0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u, 0xc5854505u,
     0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au,
     0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au,
     0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au,
     0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au, 0xfaba7a3au},
    {0xdf9f5f1fu, 0xde9e5e1eu, 0xdd9d5d1du, 0xdc9c5c1cu, 0xdb9b5b1bu, 0xda9a5a1au, 0xd9995919u, 0xd8985818u,
     0xd7975717u, 0xd6965616u, 0xd5955515u, 0xd4945414u, 0xd3935313u, 0xd2925212u, 0xd1915111u, 0xd0905010u,
     0xcf8f4f0fu, 0xce8e4e0eu, 0xcd8d4d0du, 0xcc8c4c0cu, 0xcb8b4b0bu, 0xca8a4a0au, 0xc9894909u, 0xc8884808u,
     0xc7874707u, 0xc6864606u, 0xc5854505u, 0xc4844404u, 0xc3834303u, 0xc2824202u, 0xc1814101u, 0xc0804000u,
     0xe7a76727u, 0xf4b47434u, 0xe1a16121u, 0xeeae6e2eu, 0xfbbb7b3bu, 0xe8a86828u, 0xf5b57535u, 0xe2a26222u,
     0xefaf6f2fu, 0xfcbc7c3cu, 0xe9a96929u, 0xf6b67636u, 0xe3a36323u, 0xf0b07030u, 0xfdbd7d3du, 0xeaaa6a2au,
     0xf7b77737u, 0xe4a46424u, 0xf1b17131u, 0xfebe7e3eu, 0xebab6b2bu, 0xf8b87838u, 0xe5a56525u, 0xf2b27232u,
     0xffbf7f3fu, 0xecac6c2cu, 0xf9b97939u, 0xe6a66626u, 0xf3b37333u, 0xe0a06020u, 0xedad6d2du, 0xfaba7a3au},
    {0xd1915111u, 0xc3834303u, 0xc3834303u, 0xdf9f5f1fu, 0xc0804000u, 0xd6965616u, 0xc9894909u, 0xce8e4e0eu,
     0xdc9c5c1cu, 0xd1915111u, 0xc5854505u, 0xc0804000u, 0xdf9f5f1fu, 0xcc8c4c0cu, 0xda9a5a1au, 0xc7874707u,
     0xc1814101u, 0xd3935313u, 0xde9e5e1eu, 0xc3834303u, 0xd8985818u, 0xc8884808u, 0xcf8f4f0fu, 0xd6965616u,
     0xcb8b4b0bu, 0xc0804000u, 0xdd9d5d1du, 0xc6864606u, 0xd4945414u, 0xd1915111u, 0xc2824202u, 0xcd8d4d0du,
     0xe9a96929u, 0xfebe7e3eu, 0xeeae6e2eu, 0xeeae6e2eu, 0xe2a26222u, 0xfbbb7b3bu, 0xffbf7f3fu, 0xe0a06020u,
     0xe6a66626u, 0xf5b57535u, 0xe9a96929u, 0xf2b27232u, 0xf9b97939u, 0xe3a36323u, 0xe0a06020u, 0xebab6b2bu,
     0xfdbd7d3du, 0xf0b07030u, 0xffbf7f3fu, 0xe7a76727u, 0xf7b77737u, 0xe9a96929u, 0xe4a46424u, 0xecac6c2cu,
     0xfcbc7c3cu, 0xe1a16121u, 0xeeae6e2eu, 0xf3b37333u, 0xeaaa6a2au, 0xe5a56525u, 0xfaba7a3au, 0xffbf7f3fu},
    {0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu,
     0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu,
     0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu,
     0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu, 0xc0804000u, 0xdf9f5f1fu,
     0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u,
     0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u,
     0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u,
     0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u, 0xffbf7f3fu, 0xe0a06020u},
};

// The fault: all receivers take the source that lane 0 names, as the emulator's one-offset shuffles do.
constexpr unsigned kFirst = 260, kWrong[kMaps] = {0, 248, 232, 128};
constexpr uint8_t kFirstExpected = 0x1e, kFirstSeen = 0x1f;

alignas(128) uint8_t region[4096];  // the guard only: the kernel has no shared memory
uint32_t seen[kMaps][kLanes];

uint32_t source(unsigned map, uint32_t thread) {
  const uint32_t lane = thread % 32, warp = thread / 32;
  if (map == 0) return warp ? 26 : 5;
  if (map == 1) return warp ? (13 * lane + 7) % 32 : 31 - lane;
  if (map == 2) return kArbitrary[thread];
  return (lane + warp) % 2 ? 31 : 0;  // map 3: the ends of the warp in turn, in opposite order in warp 1
}

void uniform_warp(emu::Lane* const l[32]) {
  for (uint32_t i = 0; i < 32; ++i) l[i]->out[0] = l[l[0]->in[1]]->in[0];
}

void run(uint64_t seed, bool fault) {
  memset(seen, 0, sizeof seen);
  emu::B.rng = seed;
  emu::run_grid(1, kLanes, 0, [fault] {
    const uint32_t thread = threadIdx.x, value = 0xc0804000u + thread * 0x01010101u;
    for (unsigned map = 0; map < kMaps; ++map) {
      const uint32_t in[] = {value, source(map, thread)};
      seen[map][thread] = fault ? emu::warp_op(uniform_warp, in, 2).out[0] : __shfl_sync(0xffffffffu, in[0], in[1], 32);
      __syncthreads();
    }
  });
}

bool check(uint64_t seed) {
  const uint8_t *expected = reinterpret_cast<const uint8_t*>(kExpected), *got = reinterpret_cast<const uint8_t*>(seen);
  const unsigned long long name = seed;
  run(seed, false);
  for (unsigned i = 0; i < kBytes; ++i) {
    if (got[i] == expected[i]) continue;
    fprintf(stderr, "seed %llu: map %u thread %u little-endian byte %u is 0x%02x, expected 0x%02x\n", name,
            i / kMapBytes, i % kMapBytes / 4, i % 4, unsigned(got[i]), unsigned(expected[i]));
    return false;
  }
  printf("seed %llu: %u bytes match\n", name, kBytes);

  run(seed, true);
  unsigned wrong[kMaps] = {}, first = kBytes;
  for (unsigned i = 0; i < kBytes; ++i) {
    const unsigned map = i / kMapBytes, thread = i % kMapBytes / 4;
    if (seen[map][thread] != kExpected[map][thread / 32 * 32]) {
      fprintf(stderr, "seed %llu: the fault gave map %u thread %u another word than lane 0's\n", name, map, thread);
      return false;
    }
    if (got[i] == expected[i]) continue;
    ++wrong[map];
    if (first == kBytes) first = i;
  }
  if (first != kFirst || expected[first] != kFirstExpected || got[first] != kFirstSeen ||
      memcmp(wrong, kWrong, sizeof wrong)) {
    fprintf(stderr, "seed %llu: not the declared fault (byte %u; %u, %u, %u, %u wrong)\n", name, first, wrong[0],
            wrong[1], wrong[2], wrong[3]);
    return false;
  }
  printf("seed %llu: rejected the uniform source at byte %u (0x%02x -> 0x%02x); %u, %u, %u, %u bytes wrong\n", name,
         first, unsigned(expected[first]), unsigned(got[first]), wrong[0], wrong[1], wrong[2], wrong[3]);
  return true;
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  for (uint64_t seed : {1, 2, 3}) {
    if (!check(seed)) return 1;
  }
}
