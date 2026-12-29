// SPDX-License-Identifier: Apache-2.0
// Integer register operations for tools/inline_ptx.py (outside API 1).
#ifndef CUDA_EMULATOR_PTX_BITS_H
#define CUDA_EMULATOR_PTX_BITS_H

#include "cuda_emu.h"

namespace emu::ptx::bitops {

template <class T>
inline uint32_t count_ones(T x) { return __builtin_popcountll(x); }

template <class T>
inline uint32_t leading(T x) {
  constexpr unsigned width = 8 * sizeof(T);
  return x ? unsigned(__builtin_clzll(x)) - (64 - width) : width;
}

template <bool Signed, bool Shift, class T>
inline uint32_t find(T x) {
  constexpr unsigned last = 8 * sizeof(T) - 1;
  if (Signed && (x >> last)) x = ~x;
  if (!x) return UINT32_MAX;
  return Shift ? leading(x) : last - leading(x);
}

template <class T>
inline T reverse(T x) {
  // Reverse each byte and then reverse byte order.
  uint64_t v = x;
  constexpr uint64_t one = 0x5555555555555555ULL;
  constexpr uint64_t two = 0x3333333333333333ULL;
  constexpr uint64_t nibble = 0x0f0f0f0f0f0f0f0fULL;
  v = ((v & one) << 1) | ((v >> 1) & one);
  v = ((v & two) << 2) | ((v >> 2) & two);
  v = ((v & nibble) << 4) | ((v >> 4) & nibble);
  return T(__builtin_bswap64(v) >> (64 - 8 * sizeof(T)));
}

inline uint32_t nth(uint32_t x, uint32_t base, uint32_t offset) {
  if (base > 31) stop("fns.b32: base outside 0..31");
  if (offset == 0) return (x >> base) & 1 ? base : UINT32_MAX;
  const bool down = offset >> 31;
  if (down) {
    base = 31 - base;
    x = reverse(x);
    offset = 0u - offset;
  }
  x &= UINT32_MAX << base;
  // The validity test compares the magnitude as signed. The five
  // half selections instead compare unsigned counts. They disagree
  // for abs(INT_MIN), where every selection goes right before reversal.
  if (!(offset >> 31) && count_ones(x) < offset) return UINT32_MAX;
  uint32_t index = 0;
  for (unsigned span = 16; span; span >>= 1) {
    const uint32_t count = count_ones(x & ((1u << span) - 1));
    if (count < offset) {
      offset -= count;
      index += span;
      x >>= span;
    }
  }
  return down ? 31 - index : index;
}

inline uint64_t low(uint32_t n) {
  return n >= 64 ? UINT64_MAX : (uint64_t(1) << n) - 1;
}

// Do not rely on the host's out-of-range shift rules or signed shifts.
template <bool Signed, class T>
inline T right(T x, uint32_t n) {
  constexpr unsigned width = 8 * sizeof(T);
  const uint64_t pad = Signed && (x >> (width - 1)) ? UINT64_MAX : 0;
  if (n >= width) return T(pad);
  return T((x >> n) | (pad & ~low(width - n)));
}

template <class T>
inline T left(T x, uint32_t n) {
  return n >= 8 * sizeof(T) ? T(0) : T(uint64_t(x) << n);
}

template <bool Signed, class T>
inline T extend(T x, uint32_t n) {
  if (!n) return 0;
  if (n >= 8 * sizeof(T)) return x;
  const uint64_t mask = low(n);
  return Signed && (x >> (n - 1) & 1) ? T(x | ~mask) : T(x & mask);
}

template <bool Signed, class T>
inline T extract(T x, uint32_t p, uint32_t n, const char* invalid) {
  if ((p | n) > 255) stop(invalid);
  return extend<Signed>(right<Signed>(x, p), n);
}

template <class T>
inline T insert(T x, T y, uint32_t p, uint32_t n, const char* invalid) {
  if ((p | n) > 255) stop(invalid);
  if (p >= 8 * sizeof(T)) return y;
  const T mask = T(low(n) << p);
  return (left(x, p) & mask) | (y & ~mask);
}

template <bool Clamp>
inline uint32_t mask(uint32_t p, uint32_t n) {
  if (!Clamp) { p &= 31; n &= 31; }
  // Wrap the position and length separately. The resulting bits never
  // roll past the end of the destination into bit zero.
  return left(uint32_t(low(n)), p);
}

template <bool Signed, bool Clamp>
inline uint32_t size_extend(uint32_t x, uint32_t n) {
  return extend<Signed>(x, Clamp ? n : n & 31);
}

template <bool Left, bool Clamp>
inline uint32_t funnel(uint32_t lo, uint32_t hi, uint32_t n) {
  const uint64_t pair = (uint64_t(hi) << 32) | lo;
  n = Clamp ? (n < 32 ? n : 32) : n & 31;
  return uint32_t(pair >> (Left ? 32 - n : n));
}

enum class Perm { generic, f4e, b4e, rc8, rc16, ecl, ecr };

template <Perm Mode>
inline uint32_t permute(uint32_t a, uint32_t b, uint32_t c) {
  const uint64_t src = (uint64_t(b) << 32) | a;
  const uint32_t pos = c & 3;
  uint32_t result = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t selector = (c >> (4 * i)) & 15;
    if constexpr (Mode == Perm::f4e) selector = pos + i;
    if constexpr (Mode == Perm::b4e) selector = (pos - i) & 7;
    if constexpr (Mode == Perm::rc8) selector = pos;
    if constexpr (Mode == Perm::rc16) selector = (pos & 1) * 2 + (i & 1);
    if constexpr (Mode == Perm::ecl) selector = pos > i ? pos : i;
    if constexpr (Mode == Perm::ecr) selector = pos < i ? pos : i;
    uint32_t value = uint32_t(src >> (8 * (selector & 7))) & 255;
    // Raw prmt, unlike CUDA's __byte_perm, can replicate a byte's sign.
    if (selector & 8) value = 0xff & (0u - (value >> 7));
    result |= value << (8 * i);
  }
  return result;
}

template <unsigned Width, bool Signed>
inline uint32_t lane(uint32_t x, unsigned pos) {
  return extend<Signed>(x >> (pos * Width), Width);
}

template <bool Pair, bool High, bool SignedA, bool SignedB>
inline uint32_t dot(uint32_t a, uint32_t b, uint32_t c) {
  constexpr unsigned width = Pair ? 16 : 8;
  // Use the word ring for the product and accumulation, including mixed
  // signed operands and results crossing the int32 rails.
  for (unsigned i = 0; i < 32 / width; ++i)
    c += lane<width, SignedA>(a, i) * lane<8, SignedB>(b, i + (High ? 2 : 0));
  return c;
}

template <auto Table>
inline uint32_t logic(uint32_t a, uint32_t b, uint32_t c) {
  static_assert(std::is_integral_v<decltype(Table)> && sizeof(Table) <= 8 && uint64_t(Table) <= 255,
                "lop3: expected an 8-bit truth table");
  // Select among pairs of truth bits using c, then b, then a.
  uint32_t pairs[4];
  for (unsigned i = 0; i < 4; ++i) {
    const uint32_t v = uint32_t(Table) >> (2 * i);
    pairs[i] = (~c & (0u - (v & 1))) | (c & (0u - ((v >> 1) & 1)));
  }
  const uint32_t lo = (pairs[0] & ~b) | (pairs[1] & b);
  const uint32_t hi = (pairs[2] & ~b) | (pairs[3] & b);
  return (lo & ~a) | (hi & a);
}

}  // namespace emu::ptx::bitops
#endif
