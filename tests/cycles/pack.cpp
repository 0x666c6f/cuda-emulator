// SPDX-License-Identifier: Apache-2.0
// Recover the quarter wave and reference hashes from device.cu's cycle output.
// Usage: pack cycles.bin columns.txt > steps.bin
#include <cstdint>
#include <cstdio>
#include <vector>

using U = uint32_t;
constexpr U n = 1u << 23;
struct Column {
  U first;
  std::vector<U> words;
  U get(U i) const { return words.empty() ? first : words[i]; }
};
Column cols[512][2];

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  FILE* in = std::fopen(argv[1], "rb");
  if (!in) return 2;
  for (U j = 0; j < 512; ++j) {
    const U bin = j == 0 ? 100 : j <= 100 ? j - 1 : j;
    for (U op = 0; op < 2; ++op) {
      U h[4];
      if (std::fread(h, 4, 4, in) != 4 || h[0] != bin || h[1] != op) return 3;
      auto& c = cols[bin][op];
      c.first = h[3];
      if (h[2] == 2) {
        c.words.resize(n);
        if (std::fread(c.words.data(), 4, n, in) != n || c.words[0] != c.first) return 4;
      } else if (h[2] != 0) return 5;  // no translated records in this measurement
    }
  }
  if (std::fgetc(in) != EOF || std::ferror(in) || std::fclose(in)) return 6;
  FILE* out = std::fopen(argv[2], "wx");
  if (!out) return 7;
  for (auto& pair : cols) {
    for (U op = 0; op < 2; ++op) {
      unsigned long long h = 14695981039346656037ull;
      for (U i = 0; i < n; ++i) h = (h ^ pair[op].get(i)) * 1099511628211ull;
      if (std::fprintf(out, "%016llx%c", h, op ? '\n' : ' ') < 0) return 8;
    }
  }
  if (std::fclose(out)) return 9;
  U previous = 0;
  for (U i = 0; i < n; ++i) {
    const U value = cols[125][1].get(i) ^ 0x80000000u;
    if (value != cols[125][0].get(n - 1 - i)) return 10;
    const U delta = value - previous;
    U z = (delta << 1) ^ (0u - (delta >> 31));
    while (z >= 128) {
      if (std::putchar(128 | (z & 127)) == EOF) return 11;
      z >>= 7;
    }
    if (std::putchar(z) == EOF) return 12;
    previous = value;
  }
  return std::fflush(stdout) != 0;
}
