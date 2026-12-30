// SPDX-License-Identifier: Apache-2.0
// sign_class WORDS [wrong|compare]    signbit, isnan, isinf and isfinite of a double and a float, and CUDA's names behind them, against a GB10's answers: see README.md. wrong: the opposite of each expected answer.
// compare: x < 0 in the place of signbit(x) and std::signbit(x)
// It prints the number of answers that are not the expected ones, of all.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include "device_math.h"

static_assert(std::is_same<decltype(signbit(1.0)), bool>::value && std::is_same<decltype(__signbit(1.0)), int>::value && std::is_same<decltype(__signbitf(1.0f)), int>::value, "the types of CUDA with libstdc++");

int main(int argc, char** argv) {
  const bool wrong = argc == 3 && !std::strcmp(argv[2], "wrong"), compare = argc == 3 && !std::strcmp(argv[2], "compare");
  std::FILE* const f = argc == 2 || wrong || compare ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "sign_class WORDS [wrong|compare]\n"), 2;
  const char* const names[] = {"signbit", "isnan", "isinf", "isfinite"};
  int read, answers = 0, refused = 0;
  unsigned long long v;
  unsigned w;
  char want[2][8];
  while ((read = std::fscanf(f, "%llx %x %4s %4s", &v, &w, want[0], want[1])) == 4) {
    double x;
    float y;
    std::memcpy(&x, &v, 8), std::memcpy(&y, &w, 4);
    const int is[2][4][3] = {{{compare ? x < 0 : signbit(x), compare ? x < 0 : std::signbit(x), __signbit(x)}, {isnan(x), std::isnan(x), __isnan(x)}, {isinf(x), std::isinf(x), __isinf(x)},
                              {isfinite(x), std::isfinite(x), __finite(x)}},
                             {{compare ? y < 0 : signbit(y), compare ? y < 0 : std::signbit(y), __signbitf(y)}, {isnan(y), std::isnan(y), __isnanf(y)}, {isinf(y), std::isinf(y), __isinff(y)},
                              {isfinite(y), std::isfinite(y), __finitef(y)}}};
    for (int t = 0; t < 2; ++t)
      for (int k = 0; k < 4; ++k)
        for (const int r : is[t][k]) {
          ++answers;
          if (r == ((want[t][k] - '0') ^ int(wrong))) continue;
          ++refused;
          if (argc == 2) std::fprintf(stderr, "%s of the %s %016llX is %d, not %c\n", names[k], t ? "float" : "double", t ? w : v, r, want[t][k]);
        }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
