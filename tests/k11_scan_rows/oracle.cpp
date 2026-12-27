// SPDX-License-Identifier: Apache-2.0
// The score of every (row, position) in integers: no floating point, no emulator header, no kernel text. A value is an integer
// times a fixed power of two that holds every intermediate exactly; `rounded` is the one rounding of an FP32 operation.
// Anything the fixed point cannot hold ends the program instead of being approximated.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

typedef __int128 Int;
typedef unsigned __int128 Nat;
const int kQ = 30, kK = 10, kS = 12, kW = 44;  // fraction bits of a query value, a key value, a scale and a head weight

[[noreturn]] void die(const char* what) { fprintf(stderr, "oracle: %s\n", what); exit(3); }

int length(Nat m) { int n = 0; while (m) { n++; m >>= 1; } return n; }

Int rounded(Int v) {  // to 24 significant bits, ties to even
  const Nat m = v < 0 ? -(Nat)v : (Nat)v;
  const int drop = length(m) - 24;
  if (drop <= 0) return v;
  Nat kept = m >> drop;
  const Nat rest = m - (kept << drop), half = (Nat)1 << (drop - 1);
  if (rest > half || (rest == half && (kept & 1))) kept++;
  const Int r = (Int)(kept << drop);
  return v < 0 ? -r : r;
}

// (-1)^s · mantissa · 2^exponent with `fraction` bits behind the point.
Int fixed(bool negative, uint32_t mantissa, int exponent, int fraction) {
  if (!mantissa) return 0;
  while (!(mantissa & 1)) mantissa >>= 1, exponent++;
  if (exponent + fraction < 0 || exponent + fraction > 60) die("a value the fixed point cannot hold");
  const Int v = (Int)mantissa << (exponent + fraction);
  return negative ? -v : v;
}
Int binary32(uint32_t b, int fraction) {
  const int e = b >> 23 & 255;
  if (e == 255) die("an input that is not finite");
  return fixed(b >> 31, (b & 0x7FFFFF) | (e ? 0x800000 : 0), (e ? e : 1) - 150, fraction);
}
Int e4m3(uint8_t c) {
  const int e = c >> 3 & 15;
  return fixed(c >> 7, (c & 7) | (e ? 8 : 0), (e ? e : 1) - 10, kK);
}

uint32_t bits(Int v, int fraction) {  // of a value of at most 24 significant bits
  if (!v) return 0;                   // every zero here is a sum from +0, hence +0
  Nat m = v < 0 ? -(Nat)v : (Nat)v;
  const int e = length(m) - 1 - fraction;
  if (e < -126 || e > 127) die("a score outside the normal range");
  const int shift = length(m) - 24;
  const uint32_t top = (uint32_t)(shift >= 0 ? m >> shift : m << -shift);
  return (v < 0 ? 0x80000000u : 0) | ((uint32_t)(e + 127) << 23) | (top & 0x7FFFFF);
}

template <class T> std::vector<T> get(size_t n) {
  std::vector<T> v(n);
  if (n && fread(v.data(), sizeof(T), n, stdin) != n) die("short input");
  return v;
}

int main() {
  const auto head = get<uint32_t>(3);
  const uint32_t rows = head[0], start = head[1], capacity = head[2];
  const auto keys = get<uint8_t>((size_t)capacity * 132);
  const auto q = get<uint16_t>((size_t)rows * 512);
  const auto w = get<uint32_t>((size_t)rows * 4);
  std::vector<uint32_t> out((size_t)rows * capacity);
  std::vector<Int> key(128);
  for (uint32_t p = 0; p < capacity; p++) {
    const uint8_t* record = &keys[(size_t)p * 132];
    bool nan = false;
    for (int d = 0; d < 128; d++) {
      if ((record[d] & 127) == 127) nan = true;
      else key[d] = e4m3(record[d]);
    }
    const uint32_t sb = record[128] | record[129] << 8 | record[130] << 16 | (uint32_t)record[131] << 24;
    const Int scale = binary32(sb, kS);
    if (scale <= 0 || (scale & (scale - 1))) die("a scale that is not a power of two");
    for (uint32_t r = 0; r < rows; r++) {
      if (start + r < p) continue;
      Int score = 0;
      for (int h = 0; h < 4 && !nan; h++) {  // a NaN makes each head's sum a NaN, whose maximum with 0 is 0
        Int sum = 0;
        for (int d = 0; d < 128; d++) sum = rounded(sum + binary32((uint32_t)q[((size_t)r * 4 + h) * 128 + d] << 16, kQ) * key[d]);
        if (sum < 0) sum = 0;
        if (length((Nat)sum * (Nat)scale) + 24 > 122) die("a product past 128 bits");
        score = rounded(score + rounded(binary32(w[(size_t)r * 4 + h], kW) * (sum * scale)));
      }
      out[(size_t)r * capacity + p] = bits(score, kQ + kK + kS + kW);
    }
  }
  fwrite(out.data(), 4, out.size(), stdout);
}
