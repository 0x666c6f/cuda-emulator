#include <cfenv>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#define CUDA_EMU_ENABLE_DSUB_RN
#include "cuda_builtins.h"

namespace {
using Word = uint64_t;
struct Case {
  Word x, y, expected;
};

constexpr Word neg = 1ull << 63, tiny = 1ull << 52, one = 0x3ff0000000000000ull;
constexpr Word inf = 0x7ff0000000000000ull, nan = 1ull << 51, largest = inf - 1, tie = 0x3c90000000000000ull;
constexpr Case cases[] = {
    {0, 0, 0}, {neg, neg, 0}, {0, neg, 0}, {neg, 0, neg},
    {one, one, 0}, {neg | one, neg | one, 0}, {largest, largest, 0}, {1, 1, 0},
    {tiny, tiny - 1, 1}, {tiny - 1, tiny, neg | 1}, {tiny - 1, neg | 1, tiny},
    {neg | 1, 1, neg | 2}, {0, 1, neg | 1}, {neg | 1, 0, neg | 1},
    {one, tie - 1, one}, {one, tie, one}, {one, tie + 1, one - 1},
    {one, one - 1, 0x3ca0000000000000ull}, {one, one + 1, 0xbcb0000000000000ull},
    {one, 0xbca0000000000000ull, one}, {one + 1, 0xbca0000000000000ull, one + 2},
    {largest, 1, largest}, {largest, 0xfc8fffffffffffffull, largest}, {largest, 0xfc90000000000000ull, inf},
    {neg | largest, largest, neg | inf}, {largest, neg | largest, inf},
    {inf, one, inf}, {neg | inf, one, neg | inf}, {one, inf, neg | inf}, {one, neg | inf, inf},
    {inf, neg | inf, inf}, {neg | inf, inf, neg | inf},
    // The NaNs of a GB10: a NaN of the second operand goes first, and equal infinities give one of their own.
    {inf | nan | 7, one, inf | nan | 7}, {0, neg | (inf + 1), neg | inf | nan | 1}, {inf + 5, inf | nan | 9, inf | nan | 9}, {inf + 5, inf, inf | nan | 5},
    {inf, inf, neg | inf | nan}, {neg | inf, neg | inf, neg | inf | nan},
};
constexpr unsigned n = sizeof cases / sizeof *cases;

Word sub(Word x, Word y) {
  return emu::bits<Word>(__dsub_rn(emu::bits<double>(x), emu::bits<double>(y)));
}

bool check(const Case& c) {
  const Word actual = sub(c.x, c.y);
  if (actual == c.expected) return true;
  std::fprintf(stderr, "%016" PRIx64 " - %016" PRIx64 " expected %016" PRIx64 " got %016" PRIx64 "\n",
               c.x, c.y, c.expected, actual);
  return false;
}

bool edges() {
  std::fenv_t saved;
  if (std::fegetenv(&saved)) return false;
  bool ok = true;
  for (int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    if (std::fesetround(mode)) {
      ok = false;
      break;
    }
    for (const auto& c : cases) ok &= check(c);
    // exp64 reduction with kf = -1. The precomputed products are just the negated split constants.
    const Word first = sub(0xbfe62e4300000000ull, 0xbfe62e42fee00000ull);
    ok &= first == 0xbe22000000000000ull;
    ok &= sub(first, 0xbdea39ef35793c76ull) == 0xbe205c610ca86c39ull;
    ok &= std::fegetround() == mode;
  }
  if (std::fesetenv(&saved) || !ok) return false;

  alignas(128) static thread_local uint32_t shared[2048];
  bool passed[64] = {};
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, 64, 0, [&] { passed[threadIdx.x] = check(cases[threadIdx.x % n]); });
  for (bool result : passed)
    if (!result) return false;
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (!std::strcmp(argv[1], "edges")) return edges() ? 0 : 1;
  if (!std::strcmp(argv[1], "vectors")) {
    Case c{};
    unsigned count = 0;
    while (std::scanf("%" SCNx64 " %" SCNx64 " %" SCNx64, &c.x, &c.y, &c.expected) == 3) {
      if (!check(c)) return 1;
      ++count;
    }
    std::printf("%u words matched\n", count);
    return count && std::feof(stdin) ? 0 : 2;
  }
  return 2;
}
