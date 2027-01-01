// SPDX-License-Identifier: Apache-2.0
#include "rounding.h"
#include "inputs.h"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  for (unsigned i = 0; i < samples; i++) {
    const Input a = input(i);
    if (argc == 2 && !std::strcmp(argv[1], "inputs")) {
      if (std::fwrite(&a, sizeof a, 1, stdout) != 1) return 1;
      continue;
    }
    uint64_t out[columns];
    evaluate(emu::bits<double>(a.d[0]), emu::bits<double>(a.d[1]), emu::bits<double>(a.d[2]),
             a.p, emu::bits<float>(a.s[0]), out);
    if (std::fwrite(out, sizeof out, 1, stdout) != 1) return 1;
  }
  return std::fflush(stdout) != 0;
}
