/* check.cpp: __shfl_down_sync in two blocks of two warps. verify.py builds it, and knows what it has to write.
 *
 *   check values SEED   what every thread received, as raw words
 *   check wide          whether the types of 64 bits move as their two words do
 *   check REFUSAL       a call that has to stop the process */
#include <string>
#include <type_traits>

#include "api.h"
#include "cuda_builtins.h"

#ifdef REFUSED_TYPE
REFUSED_TYPE refused(REFUSED_TYPE v) { return __shfl_down_sync(0xFFFFFFFFu, v, 1); }
#endif

namespace {

constexpr uint32_t kBlocks = 2, kThreads = 64;
alignas(128) uint8_t region[4096]; /* the guard only: the kernels have no shared memory */
uint32_t moved[3][32][kBlocks][kThreads]; /* int, unsigned, float; delta */
float reduced[kBlocks][kThreads];

/* Words that no numeric conversion keeps: large integers; signaling NaNs and negative subnormals. */
uint32_t word(uint32_t t) { return (t + 1) * 0x9E3779B1u; }
uint32_t float_word(uint32_t t) { return t & 1 ? 0x80000001u + t : 0x7F800001u + t; }

void k_move() {
  const uint32_t b = blockIdx.x, tid = threadIdx.x, t = kThreads * b + tid;
  for (uint32_t delta = 0; delta < 32; delta++) {
    const auto r = __shfl_down_sync(0xFFFFFFFFu, (int)word(t), delta);
    static_assert(std::is_same_v<decltype(r), const int>, "int down shuffle must return int");
    moved[0][delta][b][tid] = (uint32_t)r;
    moved[1][delta][b][tid] = __shfl_down_sync(0xFFFFFFFFu, word(t), delta, 32);
    moved[2][delta][b][tid] = __float_as_uint(__shfl_down_sync(0xFFFFFFFFu, __uint_as_float(float_word(t)), delta));
  }
}

/* A reduction over 24-bit numbers of different exponents. */
void k_reduce() {
  const uint32_t t = kThreads * blockIdx.x + threadIdx.x;
  float sum = ldexpf((float)(word(t) >> 8), -(int)(t % 20));
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, o);
  reduced[blockIdx.x][threadIdx.x] = sum;
}

bool wide = true;
template <class T>
void moves_wide(uint32_t t, uint32_t delta) {
  const uint32_t words[2] = {word(t), float_word(t)};
  T v;
  static_assert(sizeof v == sizeof words);
  memcpy(&v, words, sizeof v);
  const auto r = __shfl_down_sync(0xFFFFFFFFu, v, delta);
  static_assert(std::is_same_v<decltype(r), const T>);
  uint32_t got[2];
  memcpy(got, &r, sizeof got);
  const uint32_t from = t % 32 + delta < 32 ? t + delta : t;
  wide &= got[0] == word(from) && got[1] == float_word(from);
}
void k_wide() {
  for (uint32_t delta = 0; delta < 32; delta++) {
    const uint32_t t = threadIdx.x;
    moves_wide<long>(t, delta), moves_wide<unsigned long>(t, delta), moves_wide<long long>(t, delta), moves_wide<unsigned long long>(t, delta), moves_wide<double>(t, delta);
  }
}

void k_refuse(const std::string& what) {
  const uint32_t lane = threadIdx.x % 32;
  if (what == "part") __shfl_down_sync(0x7FFFFFFFu, lane, 1);
  if (what == "half" && lane < 16) __shfl_down_sync(0x0000FFFFu, lane, 1);
  if (what == "width") __shfl_down_sync(0xFFFFFFFFu, lane, 1, 16);
  if (what == "far") __shfl_down_sync(0xFFFFFFFFu, lane, 32);
  if (what == "far33") __shfl_down_sync(0xFFFFFFFFu, lane, 33u);
  if (what == "negative") __shfl_down_sync(0xFFFFFFFFu, lane, -1);
  if (what == "disagree") __shfl_down_sync(0xFFFFFFFFu, lane, lane == 7 ? 2 : 1);
  if (what == "absent" && lane != 5) __shfl_down_sync(0xFFFFFFFFu, lane, 1);
  if (what == "mixed") lane < 16 ? __shfl_down_sync(0xFFFFFFFFu, lane, 1) : __shfl_up_sync(0xFFFFFFFFu, lane, 1);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 3;
  const std::string mode = argv[1];
  emu::require_build();
  emu::shared_region(region, sizeof region);
  if (mode == "wide") {
    emu::run_grid(1, kThreads, 0, k_wide);
    return !wide;
  }
  if (mode != "values") {
    emu::run_grid(1, 32, 0, [&] { k_refuse(mode); });
    return 0;
  }
  if (argc != 3) return 3;
  emu::B.rng = strtoull(argv[2], nullptr, 10);
  emu::run_grid(kBlocks, kThreads, 0, k_move);
  emu::run_grid(kBlocks, kThreads, 0, k_reduce);
  const bool wrote = fwrite(moved, sizeof moved, 1, stdout) == 1 && fwrite(reduced, sizeof reduced, 1, stdout) == 1;
  return wrote && fflush(stdout) == 0 ? 0 : 3;
}
