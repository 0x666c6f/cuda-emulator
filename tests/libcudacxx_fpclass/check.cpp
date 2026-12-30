// SPDX-License-Identifier: Apache-2.0
// libcudacxx_fpclass WORDS [wrong]    cuda::std::fpclassify, isnormal, isnan, isinf, isfinite and signbit of a float, and the six comparisons with each of seven others, against a GB10's answers: see README.md.
// wrong: each expected answer with its last bit turned. With SIGN_BY_COMPARISON it asks x < 0 in the place of signbit(x).
// It prints the number of answers that are not the expected ones, of all.
#include <cuda/std/cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

static float number(unsigned w) { float v; std::memcpy(&v, &w, 4); return v; }

#ifdef SIGN_BY_COMPARISON
#define SIGN(x) ((x) < 0)
#else
#define SIGN(x) cuda::std::signbit(x)
#endif
static_assert(cuda::std::fpclassify(0x1p-149f) == FP_SUBNORMAL, "a constant expression keeps subnormal numbers with -ftz=true too");

int main(int argc, char** argv) {
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "libcudacxx_fpclass WORDS [wrong]\n"), 2;
#ifdef CUDA_EMU_FTZ
  const int mode = 1;
#else
  const int mode = 0;
#endif
  const char* const one[] = {"fpclassify", "isnormal", "isnan", "isinf", "isfinite", "signbit"};
  const char* const two[] = {"isgreater", "isgreaterequal", "isless", "islessequal", "islessgreater", "isunordered"};
  const unsigned others[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x00800000u, 0x7FC00000u};
  int read, answers = 0, refused = 0;
  unsigned w;
  char want[2][64];
  while ((read = std::fscanf(f, "%x %48s %48s", &w, want[0], want[1])) == 3) {
    const float x = number(w);
    int got[48] = {cuda::std::fpclassify(x), cuda::std::isnormal(x), cuda::std::isnan(x), cuda::std::isinf(x), cuda::std::isfinite(x), SIGN(x)}, n = 6;
    for (const unsigned other : others) {
      const float y = number(other);
      for (const bool r : {cuda::std::isgreater(x, y), cuda::std::isgreaterequal(x, y), cuda::std::isless(x, y), cuda::std::islessequal(x, y), cuda::std::islessgreater(x, y), cuda::std::isunordered(x, y)}) got[n++] = r;
    }
    if (std::strlen(want[mode]) != 48) return std::fprintf(stderr, "a line is short\n"), 2;
    for (int k = 0; k < 48; ++k) {
      ++answers;
      const int right = (want[mode][k] - '0') ^ int(argc == 3);
      if (got[k] == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "%s of %08X%s is %d, not %d\n", k < 6 ? one[k] : two[k % 6], w, k < 6 ? "" : " and another", got[k], right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a line ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
