// The core's indexed shuffle: every lane names its own source lane. Built and driven by check.py.
#define CUDA_EMU_SHFL_SYNC
#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr uint32_t kThreads = 64, kAll = 0xffffffffu;

// The source lane of each thread, within its own warp.
constexpr uint8_t kSource[kThreads] = {
    17, 3,  3,  31, 0, 22, 9,  14, 28, 17, 5, 0,  31, 12, 26, 7,   // warp 0
    1,  19, 30, 3,  24, 8, 15, 22, 11, 0,  29, 6, 20, 17, 2,  13,  //
    9,  30, 14, 14, 2, 27, 31, 0,  6,  21, 9, 18, 25, 3,  0,  11,  // warp 1
    29, 16, 31, 7,  23, 9, 4,  12, 28, 1,  14, 19, 10, 5, 26, 31};

// Received words, frozen as literals. Thread t sends 0xc0804000 + t * 0x01010101.
constexpr uint32_t kFrozen[kThreads] = {
    0xd1915111u, 0xc3834303u, 0xc3834303u, 0xdf9f5f1fu, 0xc0804000u, 0xd6965616u, 0xc9894909u, 0xce8e4e0eu,
    0xdc9c5c1cu, 0xd1915111u, 0xc5854505u, 0xc0804000u, 0xdf9f5f1fu, 0xcc8c4c0cu, 0xda9a5a1au, 0xc7874707u,
    0xc1814101u, 0xd3935313u, 0xde9e5e1eu, 0xc3834303u, 0xd8985818u, 0xc8884808u, 0xcf8f4f0fu, 0xd6965616u,
    0xcb8b4b0bu, 0xc0804000u, 0xdd9d5d1du, 0xc6864606u, 0xd4945414u, 0xd1915111u, 0xc2824202u, 0xcd8d4d0du,
    0xe9a96929u, 0xfebe7e3eu, 0xeeae6e2eu, 0xeeae6e2eu, 0xe2a26222u, 0xfbbb7b3bu, 0xffbf7f3fu, 0xe0a06020u,
    0xe6a66626u, 0xf5b57535u, 0xe9a96929u, 0xf2b27232u, 0xf9b97939u, 0xe3a36323u, 0xe0a06020u, 0xebab6b2bu,
    0xfdbd7d3du, 0xf0b07030u, 0xffbf7f3fu, 0xe7a76727u, 0xf7b77737u, 0xe9a96929u, 0xe4a46424u, 0xecac6c2cu,
    0xfcbc7c3cu, 0xe1a16121u, 0xeeae6e2eu, 0xf3b37333u, 0xeaaa6a2au, 0xe5a56525u, 0xfaba7a3au, 0xffbf7f3fu};

alignas(128) uint8_t region[4096];  // the guard only: the kernel has no shared memory
uint32_t words[kThreads];
float floats[kThreads];

// 64 different words of both signs: infinities, quiet and signaling NaNs with payloads, zeros, subnormals and normals.
uint32_t pattern(uint32_t t) {
  constexpr uint32_t base[] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
                               0u,          0x80000000u, 0x3f800000u, 0xbf800000u};
  return base[t % 8] | t / 8;
}

template <class F>
void launch(uint64_t seed, F body) {
  emu::B.rng = seed;
  emu::run_grid(1, kThreads, 0, body);
}

bool same(const char* what, uint64_t seed, const uint32_t* got, const uint32_t* want) {
  uint32_t wrong = 0, first = 0;
  for (uint32_t t = kThreads; t-- > 0;)
    if (got[t] != want[t]) ++wrong, first = t;
  printf("seed %u %s: %u of 64 words wrong", unsigned(seed), what, wrong);
  if (wrong) printf(", thread %u has 0x%08x for 0x%08x", first, got[first], want[first]);
  printf("\n");
  return wrong == 0;
}

bool values() {
  uint32_t want[kThreads], got[kThreads];
  for (uint32_t t = 0; t < kThreads; ++t) want[t] = pattern(t / 32 * 32 + kSource[t]);
  bool ok = true;
  for (uint64_t seed : {1, 2, 3}) {
    memset(words, 0, sizeof words);
    memset(floats, 0, sizeof floats);
    launch(seed, [] {
      const uint32_t t = threadIdx.x;
      words[t] = __shfl_sync(kAll, 0xc0804000u + t * 0x01010101u, kSource[t]);
      floats[t] = emu::shuffle_index(kAll, __uint_as_float(pattern(t)), kSource[t], 32);
    });
    memcpy(got, floats, sizeof got);
    ok &= same("uint32_t", seed, words, kFrozen);
    ok &= same("float", seed, got, want);
  }
  return ok;
}

// Thread 37 alone passes the bad argument, so the message must name it.
void refuse(uint32_t mask, uint32_t from, uint32_t width) {
  launch(1, [=] {
    const bool bad = threadIdx.x == 37;
    (void)__shfl_sync(bad ? mask : kAll, 1u, bad ? from : 0u, bad ? width : 32u);
  });
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  const char* mode = argc == 2 ? argv[1] : "";
  if (!strcmp(mode, "values")) return values() ? 0 : 1;
  if (!strcmp(mode, "mask")) refuse(0x0000ffffu, 0, 32);
  if (!strcmp(mode, "width")) refuse(kAll, 0, 24);
  if (!strcmp(mode, "caller")) refuse(~(1u << 5), 0, 32);
  return 2;
}
