#include <cfenv>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "cuda_builtins.h"

static_assert(std::is_same_v<decltype(&__ddiv_rn), double (*)(double, double)>);

namespace {
using Word = uint64_t;
constexpr Word neg = 1ull << 63, tiny = 1ull << 52, one = 0x3ff0000000000000ull, two = one + tiny;
constexpr Word inf = 0x7ff0000000000000ull, quiet = 0x7ff8000000000000ull, none = neg | quiet;  // none: a GB10's NaN where no operand is one
struct Case {
  Word a, b, expected;
};
constexpr Case edges[] = {
    {0, 0, none},  // a zero weight over an all-zero total
    {5, two, 2}, {3, two, 2}, {1, two, 0}, {1, two - 1, 1}, {neg | 1, two + 1, neg},
    {2 * tiny - 1, two, tiny}, {tiny, two, tiny / 2}, {1, 1, one}, {tiny, 1, 0x4330000000000000ull},
    {one, 0x4008000000000000ull, 0x3fd5555555555555ull},  // 1/3 rounds down
    {one, 0x4024000000000000ull, 0x3fb999999999999aull},  // 1/10 rounds up
    {inf - 1, one, inf - 1}, {inf - 1, neg | (one - 1), neg | inf},
    {one, neg, neg | inf}, {neg, one, neg}, {neg, neg | one, 0}, {one, neg | inf, neg},
    {neg | inf, neg, inf}, {inf, neg | inf, none}, {neg | quiet, one, neg | quiet}, {0, inf + 1, quiet | 1},
    {inf + 5, neg | quiet | 9, quiet | 5},  // the first of two
};

bool check(Case c) {
  const Word actual = emu::bits<Word>(__ddiv_rn(emu::bits<double>(c.a), emu::bits<double>(c.b)));
  if (actual == c.expected) return true;
  std::fprintf(stderr, "%016" PRIx64 " / %016" PRIx64 " expected %016" PRIx64 " got %016" PRIx64 "\n",
               c.a, c.b, c.expected, actual);
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) {
    const int saved = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
      if (std::fesetround(mode)) return 2;
      for (auto c : edges)
        if (!check(c)) return 1;
      if (std::fegetround() != mode) return 2;
    }
    return std::fesetround(saved) ? 2 : 0;
  }
  if (argc != 2 || std::strcmp(argv[1], "vectors")) return 2;
  Case c{};
  unsigned count = 0;
  while (std::scanf("%" SCNx64 " %" SCNx64 " %" SCNx64, &c.a, &c.b, &c.expected) == 3) {
    if (!check(c)) return 1;
    ++count;
  }
  std::printf("%u words matched\n", count);
  return count && std::feof(stdin) ? 0 : 2;
}
