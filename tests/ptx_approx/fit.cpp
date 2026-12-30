// SPDX-License-Identifier: Apache-2.0
// Recover the integer square-root polynomials directly from the GB10 sweep.
// The rest of the sweep is checked by the emulator replay, not used as a model.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using I = int64_t;
using U = uint32_t;
constexpr I period = 1 << 17, quantum = 1 << 17, grid = 1 << 15;

// Sum unordered products of mantissa bits. Equal indices contribute once.
// Two copies of each unequal pair are combined before omitting low columns.
static constexpr I truncated_square(U x) {
  I sum = 0;
  for (int a = 0; a != 17; ++a) {
    if (!(x >> a & 1u)) continue;
    for (int b = a; b != 17; ++b) {
      const int column = a + b + (a != b);
      if (column >= 19 && (x >> b & 1u)) sum += 1 << (column - 19);
    }
  }
  return sum;
}

static I ceiling(I v, I d) { return v / d + (v % d > 0); }
static I floor_div(I v, I d) { return v / d - (v % d < 0); }

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  FILE* f = fopen(argv[1], "rb");
  if (!f) return 2;
  std::vector<U> words(12 * period);
  std::vector<I> sq(period), y(period);
  for (U j = 0; j < period; ++j) sq[j] = truncated_square(j);
  constexpr I a = period / 2, b = period - 1;
  const I A = sq[a], B = sq[b], det = a * B - b * A;
  if (det <= 0) return 3;
  unsigned plain = 0, solved = 0;
  for (U s = 0; s < 128; ++s) {
    if (fread(words.data(), sizeof(U), words.size(), f) != words.size()) return 4;
    for (I j = 0; j < period; ++j) {
      if (words[12*j] != words[12*j + 1] || words[12*j] < 0x3f800000u || words[12*j] >= 0x40000000u) return 5;
      y[j] = I(words[12*j] - 0x3f000000u) * quantum;
    }

    // y[j] <= c0 + c1*j + c2*sq[j] < y[j] + quantum. Subtract the
    // inequality at zero from the other two. The error in either difference
    // is at most quantum-1. Bound both integral coefficients by Cramer's rule.
    const I p = y[a] - y[0], q = y[b] - y[0];
    const I num1 = p * B - q * A, err1 = (quantum - 1) * (B + A);
    const I num2 = a * q - b * p, err2 = (quantum - 1) * (a + b);
    unsigned candidates = 0;
    for (I c1 = ceiling(num1 - err1, det); c1 <= floor_div(num1 + err1, det); ++c1) {
      for (I c2 = ceiling(num2 - err2, det); c2 <= floor_div(num2 + err2, det); ++c2) {
        I lo = y[0], hi = lo + quantum - 1;
        for (I t = 0; t < period && lo <= hi; ++t) {
          const I j = (t * 41243) % period;  // odd stride visits every input
          const I bound = y[j] - c1 * j - c2 * sq[j];
          if (bound > lo) lo = bound;
          if (bound + quantum - 1 < hi) hi = bound + quantum - 1;
        }
        for (I c0 = ceiling(lo + 1, grid) * grid - 1; c0 <= hi; c0 += grid) {
          if (++candidates != 1) return 6;
          for (I j = 0; j < period; ++j) {
            if ((c0 + c1 * j + c2 * sq[j]) / quantum != y[j] / quantum) return 7;
            plain += (c0 + c1 * j + c2 * (j*j >> 19)) / quantum != y[j] / quantum;
          }
          printf("{%lld, %lld, %lld},%s", (long long)c0, (long long)c1, (long long)c2, s % 4 == 3 ? "\n" : " ");
        }
      }
    }
    if (candidates != 1) return 8;
    ++solved;
  }
  if (fgetc(f) != EOF || fclose(f) || !plain) return 9;
  fprintf(stderr, "%u unique segments, 16777216 exact words, full square missed %u\n", solved, plain);
}
