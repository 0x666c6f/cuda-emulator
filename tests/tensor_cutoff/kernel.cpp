// CPU kernel fixture: chained FP16 and scaled E4M3 MMAs, then packed BF16. It knows no expected value and no rule.
//
// Five cases of three frames, each 32 lanes x 8 words (r0-r3 A, r4 r5 B, r6 scale A, r7 scale B):
//   0  C = 0, large and small products   1  C = 0, large products   2  C = the result of 1, small products
// Block b has two warps. Warp w runs case (b + w) % 5 into copy w of the output, so two different instructions are in flight.
#include <cstdio>
#include <cstring>
#include "api.h"
#include "mma_gb10.h"
#include "sqrt_bf16_rn.h"
#include "cuda_builtins.h"

namespace {
using Word = uint32_t;
constexpr int Cases = 5, Frames = 3, Head = 4, Copies = 2, CaseOut = Head + Frames * 192, CopyOut = Cases * CaseOut;
constexpr Word Magic = 0x47324435u, Done = 0x600d600du, Refused = 0xbad05e1eu;
struct Input {
  Word head[Cases][Head], frame[Cases][Frames][32][8];
};
struct Output {
  Word word[Copies][CopyOut];
  uint8_t turn[Cases * Copies * Frames];  // which warp and frame got its result when: the schedule, not a result
};
static_assert(sizeof(Input) == 15440 && sizeof(Output) == 2 * 11600 + 32);

alignas(128) thread_local Word shared[1024];  // the kernel has no shared memory; a launch wants its 4096 guard bytes

// lane: lanes 22 and 29 read each other's words. selector: the compiled selectors are not the file's, and the case refuses.
// forced: the same, but the case runs anyway.
enum Fault { clean, lane, selector, forced };

template <int BA = -1, int TA = 0, int BB = 0, int TB = 0>
void trial(int number, const Input& x, Output& y, int& turns, Fault fault) {
  constexpr bool half = BA < 0;
  constexpr Word mine = half ? 0xffffu : Word(BA | TA << 4 | BB << 8 | TB << 12);
  const int me = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int from = fault == lane && (me == 22 || me == 29) ? 51 - me : me;
  const Word* head = x.head[number];
  Word* out = y.word[warp] + CaseOut * number;
  const Word lanes = __ballot_sync(0xffffffffu, 1);
  const bool good = head[0] == Magic && head[1] == Word(number) && head[2] == mine && head[3] == Word(Frames);
  if (good || fault == forced) {
    float d[4];
    for (int k = 0; k < Frames; ++k) {
      const Word* p = x.frame[number][k][from];
      Word* q = out + Head + 192 * k;
      if (k < 2) d[0] = d[1] = d[2] = d[3] = 0.0f;
      if constexpr (half) emu::mma_fp16(d, p, p + 4);
      else emu::mma_gb10::e4m3<BA, TA, BB, TB>(d, p, p + 4, p[6], p[7]);
      if (me == 0) y.turn[turns++] = uint8_t(Frames * (Copies * blockIdx.x + warp) + k);
      for (int j = 0; j < 4; ++j) std::memcpy(q + 8 * (me / 4 + 8 * (j / 2)) + 2 * (me % 4) + j % 2, d + j, 4);
      for (int j = 0; j < 2; ++j) q[128 + 32 * j + me] = emu::bf16x2_rn(d[2 * j + 1], d[2 * j]);
    }
  }
  __syncwarp();
  if (me == 0) {
    out[0] = good ? Done : Refused;
    out[1] = mine;
    out[2] = head[2];
    out[3] = lanes;
  }
}

void grids(const Input& x, Output& y, int& turns, Fault fault) {
  const bool other = fault == selector || fault == forced;
  const int number = (blockIdx.x + threadIdx.x / 32) % Cases;
  switch (number) {
    case 0: return trial<>(number, x, y, turns, fault);
    case 1: return other ? trial<1, 0, 0, 0>(number, x, y, turns, fault) : trial<0, 0, 0, 0>(number, x, y, turns, fault);
    case 2: return other ? trial<1, 1, 2, 0>(number, x, y, turns, fault) : trial<1, 1, 2, 3>(number, x, y, turns, fault);
    case 3: return other ? trial<3, 1, 1, 2>(number, x, y, turns, fault) : trial<3, 0, 1, 2>(number, x, y, turns, fault);
    case 4: return other ? trial<2, 0, 0, 1>(number, x, y, turns, fault) : trial<2, 1, 3, 1>(number, x, y, turns, fault);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '3') return 2;
  const Fault fault = Fault(argv[1][0] - '0');
  static Input x, saved;
  static Output y;
  static int turns;
  if (std::fread(&x, 1, sizeof x, stdin) != sizeof x || std::fgetc(stdin) != EOF || std::ferror(stdin)) return 3;
  saved = x;
  std::memset(&y, 0xa5, sizeof y);
  emu::require_build();
  emu::B.rng = 2209;
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3(Cases), 32 * Copies, 0, [=] { grids(x, y, turns, fault); });
  if (emu::launch_count() != 1 || std::memcmp(&x, &saved, sizeof x)) return 4;
  if (std::fwrite(&y, 1, sizeof y, stdout) != sizeof y || std::fflush(stdout)) return 5;
}
