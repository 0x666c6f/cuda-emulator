// SPDX-License-Identifier: Apache-2.0
// jn_rescale PAIRS [wrong]    jnf of CUDA 13.0 and 13.5 against a GB10's answers where its recurrence comes to 1e15: see README.md. wrong: each expected word with its last bit turned
// It prints the number of answers that are not the expected ones, of all.
#include <cstdio>
#include <cstring>
#include "device_math.h"

int main(int argc, char** argv) {
  using emu::device_math::Functions;
  std::FILE* const f = argc == 2 || (argc == 3 && !std::strcmp(argv[2], "wrong")) ? std::fopen(argv[1], "r") : nullptr;
  if (!f) return std::fprintf(stderr, "jn_rescale PAIRS [wrong]\n"), 2;
  int n, read, answers = 0, refused = 0;
  unsigned x, want[2];
  while ((read = std::fscanf(f, "%d %x %x %x", &n, &x, &want[0], &want[1])) == 4) {
    float v;
    std::memcpy(&v, &x, 4);
    const float is[] = {jnf(n, v), Functions::jn<13000>(n, v), Functions::jn<13050>(n, v)};
    for (const float r : is) {
      unsigned w;
      std::memcpy(&w, &r, 4);
      const unsigned right = want[emu::fast_math::kFtz] ^ unsigned(argc == 3);
      ++answers;
      if (w == right) continue;
      ++refused;
      if (argc == 2) std::fprintf(stderr, "jnf(%d, %08X) is %08X, not %08X\n", n, x, w, right);
    }
  }
  std::fclose(f);
  if (read != EOF) return std::fprintf(stderr, "a pair ends early\n"), 2;
  std::printf("%d of %d refused\n", refused, answers);
}
