// The new header first and alone, so that it has to bring all it needs.
#include <sqrt_bf16_rn.h>

#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "words.h"

static_assert(std::is_same<decltype(&__fsqrt_rn), float (*)(float)>::value, "__fsqrt_rn");
static_assert(std::is_same<decltype(&emu::bf16_rn), uint16_t (*)(float)>::value, "emu::bf16_rn");
static_assert(std::is_same<decltype(&emu::bf16x2_rn), uint32_t (*)(float, float)>::value, "emu::bf16x2_rn");

static void compute(Words &w) {
  const float a = emu::bits<float>(w.a), b = emu::bits<float>(w.b);
  if (w.op == 's') {
    w.out[0] = emu::bits<uint32_t>(__fsqrt_rn(a));
    return;
  }
  w.out[0] = emu::bf16_rn(a);
  w.out[1] = emu::bf16_rn(b);
  w.out[2] = emu::bf16x2_rn(a, b);
}

void host(std::vector<Words> &cases) {
  const int before = std::fegetround();
  const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  for (Words &w : cases) {
    for (int mode : modes) {
      Words again = {w.op, w.a, w.b, {0, 0, 0}};
      if (std::fesetround(mode)) std::abort();
      compute(again);
      if (mode == FE_TONEAREST) w = again;
      if (std::memcmp(w.out, again.out, sizeof w.out)) {
        std::fprintf(stderr, "%c %08x %08x depends on the host's rounding mode\n", w.op, w.a, w.b);
        std::exit(4);
      }
    }
  }
  if (std::fesetround(before)) std::abort();
}

int main() {
  std::vector<Words> cases;
  char op;
  unsigned a, b;
  int n;
  while ((n = std::scanf(" %c %x %x", &op, &a, &b)) == 3) {
    if (op != 's' && op != 'p') return 2;
    cases.push_back({op, a, b, {0, 0, 0}});
  }
  if (n != EOF || cases.empty()) return 2;
  std::vector<Words> grid = cases;
  kernel(grid);
  host(cases);
  for (const std::vector<Words> *part : {&cases, &grid})
    for (const Words &w : *part) std::printf("%c %08x %08x %08x %08x %08x\n", w.op, w.a, w.b, w.out[0], w.out[1], w.out[2]);
  return std::fflush(stdout) ? 3 : 0;
}
