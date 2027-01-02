// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// The two first halfwords each visit all 65,536 bit patterns. The other
// inputs give the floating operations a separate panel of double operands.
using U128 = unsigned __int128;
using U = uint32_t;
using L = uint64_t;
struct alignas(16) Limbs { L __x, __y; };
struct alignas(16) Example { U128 before, operand, compare; };
struct Trial { Example word, fp; };
constexpr U rows = 65536, threads = 64, stride = 1748, operations = 165;
static_assert(sizeof(Trial) == 96 && sizeof(Limbs) == 16);

inline L sample(L& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

inline Trial make_input(U i) {
  L s = L(i + 17) * 0x93151b206e4974b3ull;
  auto word = [&]() {
    U128 lo = sample(s);
    return U128(sample(s)) << 64 | lo;
  };
  U128 pre = word(), operand = word();
  if (i < 1024) {
    pre = U128(1) << (i & 127);
    if (i & 128) pre = ~pre;
    if (i & 256) pre = (i & 512) ? ~U128(0) : 0;
    operand = i & 512 ? pre : ~pre;
  }
  pre = (pre & ~U128(65535)) | i;
  operand = (operand & ~U128(65535)) | uint16_t(35271u * i + 137);
  U128 cmp = pre;
  if (i & 1) cmp ^= U128(1) << ((i / 4) % 32);
  if (i & 2) cmp ^= U128(1) << (32 + (i / 4) % 96);
  Trial t{{pre, operand, cmp}, {word(), word(), word()}};
  // Left and right operands independently cover the rails in both
  // orders, including NaNs with unequal signs, payloads and quiet bits.
  constexpr L special[] = {
    0, 0x8000000000000000ull, 1, 0x8000000000000001ull, 0x000fffffffffffffull,
    0x800fffffffffffffull, 0x0010000000000000ull, 0x8010000000000000ull,
    0x0010000000000001ull, 0x3ff0000000000000ull, 0xbff0000000000000ull,
    0x3ff0000000000001ull, 0x3ca0000000000000ull, 0xbca0000000000000ull,
    0x7fefffffffffffffull, 0xffefffffffffffffull, 0x7ff0000000000000ull,
    0xfff0000000000000ull, 0x7ff0000000000001ull, 0xfff0000012345678ull,
    0x7ff80000000deadeull, 0xffffffffffffffffull, 0x7fffffffffffffffull,
    0x7ff40000000aabbcull, 0x0000000080000000ull, 0x0000000000000001ull,
    0x0000000080000001ull, 0x00000000007fffffull, 0x00000000807fffffull,
    0x0000000000800000ull, 0x0000000080800000ull, 0x0000000000800001ull,
    0x000000003f800000ull, 0x00000000bf800000ull, 0x000000003f800001ull,
    0x0000000033800000ull, 0x00000000b3800000ull, 0x000000007f7fffffull,
    0x00000000ff7fffffull, 0x000000007f800000ull, 0x00000000ff800000ull,
    0x000000007f800001ull, 0x00000000ff810023ull, 0x000000007fcabcdeull,
    0x00000000ffffffffull, 0x000000007fffffffull, 0x00000000ffea1234ull,
    0x000000007fa12345ull,
  };
  constexpr U n = sizeof(special) / sizeof(special[0]);
  if (i < n * n) {
    t.fp.before = special[i / n];
    t.fp.operand = special[i % n];
  } else if (i < 16384) {
    // All double exponent fields, opposite signs and cancellation at
    // normal/subnormal boundaries. The low bits inject small FP32 words.
    L exponent = L(i % 2048) << 52;
    t.fp.before = exponent | (i & 2048 ? 1ull << 63 : 0) | (L(t.fp.before) & 0x007fffffull);
    t.fp.operand = (L(t.fp.before) ^ (1ull << 63)) + ((i >> 12) & 1);
  } else if (i < 32768) {
    t.fp.before = U(t.fp.before) & 0x807fffffu;
    t.fp.operand = (U(t.fp.operand) & 0x807fffffu) | (i & 1 ? 0x00800000u : 0u);
  }
  return t;
}

// PTX does not select a payload between two different input NaNs. A
// GB10 shared FP64 add may select either, depending on operand order.
inline bool distinct(L a, L b) {
  constexpr L mag = 0x7fffffffffffffffull, inf = 0x7ff0000000000000ull, quiet = 1ull << 51;
  return (a & mag) > inf && (b & mag) > inf && (a | quiet) != (b | quiet);
}
