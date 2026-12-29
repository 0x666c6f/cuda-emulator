#include <cfenv>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#define CUDA_EMU_ENABLE_DOUBLE_RN
#include "cuda_builtins.h"

namespace {
using Word = uint64_t;
struct Case {
  char op;
  Word x, y, expected;
};

constexpr Word neg = 1ull << 63, one = 0x3ff0000000000000ull, tiny = 1ull << 52;
constexpr Word half = 0x3fe0000000000000ull, tie = 0x3ca0000000000000ull, maxval = 0x7fefffffffffffffull, inf = maxval + 1, nan = 1ull << 51;
constexpr Case cases[] = {
    {'+', neg, neg, neg}, {'+', neg, 0, 0}, {'+', one, neg | one, 0},
    {'+', one, tie, one}, {'+', one + 1, tie, one + 2}, {'+', one, tie + 1, one + 1},
    {'+', one, neg | 0x3c90000000000000ull, one},  // half-step below one
    {'+', one, neg | 0x3c90000000000001ull, one - 1},
    {'+', tiny - 1, 1, tiny}, {'+', neg | tiny, tiny - 1, neg | 1},
    {'+', maxval, 1, maxval}, {'+', maxval, maxval, maxval + 1},
    {'*', neg, one, neg}, {'*', neg, neg, 0}, {'*', tiny, half, tiny / 2},
    {'*', neg | 1, half, neg}, {'*', 3, half, 2}, {'*', 5, half, 2},
    {'*', tiny, one - 1, tiny}, {'*', 1, 1, 0}, {'*', neg | maxval, one, neg | maxval},
    {'*', maxval, one + 1, maxval + 1}, {'*', one + 1, one + 1, one + 2},
    {'+', inf, neg | one, inf}, {'+', one, neg | inf, neg | inf}, {'+', inf, inf, inf}, {'*', inf, neg | 1, neg | inf}, {'*', neg | inf, neg | inf, inf},
    // The NaNs of a GB10: a NaN of the second operand goes first, and where neither is one it has one of its own.
    {'+', inf + 5, one, inf | nan | 5}, {'+', inf + 5, neg | (inf + 9), neg | inf | nan | 9}, {'+', inf, neg | inf, neg | inf | nan}, {'+', neg | inf, inf, neg | inf | nan},
    {'*', neg | (inf + 5), 0, neg | inf | nan | 5}, {'*', inf + 5, inf + 9, inf | nan | 9}, {'*', inf, 0, neg | inf | nan}, {'*', neg, inf, neg | inf | nan},
};
constexpr unsigned n = sizeof cases / sizeof *cases;

bool check(const Case& c) {
  const double a = emu::bits<double>(c.x), b = emu::bits<double>(c.y);
  const Word actual = emu::bits<Word>(c.op == '+' ? __dadd_rn(a, b) : __dmul_rn(a, b));
  if (actual == c.expected) return true;
  std::fprintf(stderr, "%016" PRIx64 " %c %016" PRIx64 " expected %016" PRIx64 " got %016" PRIx64 "\n",
               c.x, c.op, c.y, c.expected, actual);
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
    // (1 + 2^-52)(1 - 2^-52) rounds to 1 before the addition. Fusion gives -2^-104.
    const double a = emu::bits<double>(one + 1), b = emu::bits<double>(one - 2);
    ok &= emu::bits<Word>(__dadd_rn(__dmul_rn(a, b), -1.0)) == 0;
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
    while (std::scanf(" %c %" SCNx64 " %" SCNx64 " %" SCNx64, &c.op, &c.x, &c.y, &c.expected) == 4) {
      if (c.op != '+' && c.op != '*') return 2;
      if (!check(c)) return 1;
      ++count;
    }
    std::printf("%u words matched\n", count);
    return count && std::feof(stdin) ? 0 : 2;
  }
  return 2;
}
