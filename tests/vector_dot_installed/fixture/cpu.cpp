// SPDX-License-Identifier: Apache-2.0
#include "evaluate.h"
#include <cstdio>

int main() {
  Input in;
  while (std::fread(&in, 1, sizeof in, stdin) == sizeof in) {
    const Output out = evaluate(in);
    if (std::fwrite(&out, sizeof out, 1, stdout) != 1) return 1;
  }
  return std::ferror(stdin) || std::fflush(stdout) == EOF;
}
