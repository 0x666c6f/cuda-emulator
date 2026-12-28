/* ops_ada.h: opt-in Ada Lovelace (sm_89, RTX 4060 Ti, CUDA 13.5) conversions, directed FP32 rounding,
 * scoped FP64 NaN/Inf profile, half2/bf162 operations, and SFU (MUFU) models.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Outside API 1. Leaves emu/arith.h, emu/fdiv_rn.h, emu/fsub_rn.h, and emu/tensor_inputs.h defaults unchanged.
 * Pure integer / IEEE-754 bit-level arithmetic: independent of host fesetround() and FTZ/DAZ state. */
#ifndef CUDA_EMU_OPS_ADA_H
#define CUDA_EMU_OPS_ADA_H

#include <math.h>
#include <stdint.h>

#include "arith.h"

namespace emu {
namespace ops_ada {

enum Rnd { RN = 0, RZ = 1, RU = 2, RD = 3 };

namespace detail {

inline uint32_t round_inc(uint32_t sign, uint32_t lsb, uint64_t rem, uint64_t half, Rnd rm) {
  if (rem == 0ull) return 0u;
  switch (rm) {
    case RN: return (rem > half || (rem == half && lsb != 0u)) ? 1u : 0u;
    case RZ: return 0u;
    case RU: return sign == 0u ? 1u : 0u;
    case RD: return sign != 0u ? 1u : 0u;
  }
  return 0u;
}

inline uint32_t overflow_f32(uint32_t sign, Rnd rm) {
  const bool to_inf = (rm == RN) || (rm == RU && sign == 0u) || (rm == RD && sign != 0u);
  return sign | (to_inf ? 0x7F800000u : 0x7F7FFFFFu);
}

inline uint32_t pack_f32_sig(uint32_t sign, int32_t exp_unb, unsigned __int128 m, int frac_bit, Rnd rm) {
  if (m == 0) return rm == RD ? 0x80000000u : 0u;
  int top = -1;
  const uint64_t hi = static_cast<uint64_t>(m >> 64), lo = static_cast<uint64_t>(m);
  top = hi ? (127 - __builtin_clzll(hi)) : (63 - __builtin_clzll(lo));
  const int32_t e_real = exp_unb + (top - frac_bit);
  if (e_real > 127) return overflow_f32(sign, rm);
  // Target LSB position so that normal significand has 24 bits (subnormal has floor e = -149).
  const int32_t lsb_exp = (e_real < -126 ? -126 : e_real) - 23;
  const int shift = lsb_exp - (exp_unb - frac_bit);
  uint64_t q = 0ull, rem = 0ull, half = 0ull;
  if (shift <= 0) {
    q = static_cast<uint64_t>(m << (-shift));
  } else if (shift >= 128) {
    q = 0ull; rem = 1ull; half = 2ull;
  } else {
    q = static_cast<uint64_t>(m >> shift);
    const unsigned __int128 mask = (static_cast<unsigned __int128>(1) << shift) - 1;
    const unsigned __int128 r = m & mask;
    if (shift == 1) {
      rem = r ? 1ull : 0ull; half = 1ull;
    } else {
      const unsigned __int128 h = static_cast<unsigned __int128>(1) << (shift - 1);
      rem = (r == 0) ? 0ull : (r < h ? 1ull : (r == h ? 2ull : 3ull));
      half = 2ull;
    }
  }
  q += round_inc(sign, static_cast<uint32_t>(q & 1ull), rem, half, rm);
  const int32_t biased = (e_real < -126) ? 1 : (e_real + 127);
  const uint32_t out = (static_cast<uint32_t>(biased - 1) << 23) + static_cast<uint32_t>(q);
  if (out >= 0x7F800000u) return overflow_f32(sign, rm);
  return sign | out;
}

inline uint16_t pack_fp16_rn_from_f32(uint32_t u) {
  const uint32_t sign = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7FFFu;
  if (a >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e >= 113u) {
    const uint32_t v = a - (112u << 23), q = v >> 13, rem = v & 0x1FFFu;
    return static_cast<uint16_t>(sign | (q + (rem > 0x1000u || (rem == 0x1000u && (q & 1u)))));
  }
  if (e < 102u) return static_cast<uint16_t>(sign);
  const uint32_t sh = 126u - e, m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
  return static_cast<uint16_t>(sign | (q + (rem > half || (rem == half && (q & 1u)))));
}

inline uint16_t pack_bf16_rn_from_f32(uint32_t u) {
  const uint32_t sign = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return 0x7FFFu;
  if (a == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7F80u);
  const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(r >> 16);
}

inline uint8_t pack_e4m3_rn_sat(uint32_t u) {
  const uint32_t sign = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7Fu;
  if (a >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
  if (e >= 121u) {
    const uint32_t v = a - (120u << 23), q = v >> 20, rem = v & 0xFFFFFu;
    return static_cast<uint8_t>(sign | (q + (rem > 0x80000u || (rem == 0x80000u && (q & 1u)))));
  }
  if (e < 117u) return static_cast<uint8_t>(sign);
  const uint32_t sh = 141u - e, m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
  return static_cast<uint8_t>(sign | (q + (rem > half || (rem == half && (q & 1u)))));
}

inline uint8_t pack_e5m2_rn_sat(uint32_t u) {
  const uint32_t sign = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7Fu;
  if (a >= 0x47600000u) return static_cast<uint8_t>(sign | 0x7Bu);
  if (e >= 113u) {
    const uint32_t v = a - (112u << 23), q = v >> 21, rem = v & 0x1FFFFFu;
    return static_cast<uint8_t>(sign | (q + (rem > 0x100000u || (rem == 0x100000u && (q & 1u)))));
  }
  if (e < 110u) return static_cast<uint8_t>(sign);
  const uint32_t sh = 134u - e, m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
  return static_cast<uint8_t>(sign | (q + (rem > half || (rem == half && (q & 1u)))));
}

inline uint16_t e4m3_to_f16_one(uint8_t code) {
  if ((code & 0x7Fu) == 0x7Fu) return 0x7FFFu;
  const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 8;
  const uint32_t e = (code >> 3) & 15u, m = code & 7u;
  if (e == 0u) {
    if (m == 0u) return static_cast<uint16_t>(sign);
    int ex = -6;
    uint32_t mm = m;
    while (mm < 8u) { mm <<= 1; --ex; }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ex + 15) << 10) | ((mm - 8u) << 7));
  }
  return static_cast<uint16_t>(sign | ((e + 8u) << 10) | (m << 7));
}

inline uint16_t e5m2_to_f16_one(uint8_t code) {
  if ((code & 0x7Fu) > 0x7Cu) return 0x7FFFu;
  return static_cast<uint16_t>((static_cast<uint32_t>(code) << 8) & 0xFFFFu);
}

inline uint32_t f32_add_core(uint32_t ua, uint32_t ub, Rnd rm) {
  uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u || ab > 0x7F800000u) return kNan;
  if (aa == 0x7F800000u || ab == 0x7F800000u) {
    if (aa == 0x7F800000u && ab == 0x7F800000u && ((ua ^ ub) >> 31) != 0u) return kNan;
    return aa == 0x7F800000u ? ua : ub;
  }
  if (aa == 0u && ab == 0u) return (rm == RD ? (ua | ub) : (ua & ub)) & 0x80000000u;
  if (aa == 0u) return ub;
  if (ab == 0u) return ua;
  if (aa == ab && ((ua ^ ub) >> 31) != 0u) return rm == RD ? 0x80000000u : 0u;
  if (aa < ab) { uint32_t t = ua; ua = ub; ub = t; t = aa; aa = ab; ab = t; }
  const uint32_t sa = ua & 0x80000000u, sb = ub & 0x80000000u;
  const uint32_t er_a = aa >> 23, er_b = ab >> 23;
  const int32_t ea = (er_a ? static_cast<int32_t>(er_a) : 1) - 127;
  const int32_t eb = (er_b ? static_cast<int32_t>(er_b) : 1) - 127;
  const unsigned __int128 ma = static_cast<unsigned __int128>(er_a ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu)) << 32;
  unsigned __int128 mb = static_cast<unsigned __int128>(er_b ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu)) << 32;
  const int32_t diff = ea - eb;
  if (diff >= 56) mb = mb ? 1 : 0;
  else if (diff > 0) {
    const unsigned __int128 sticky = (mb & ((static_cast<unsigned __int128>(1) << diff) - 1)) ? 1 : 0;
    mb = (mb >> diff) | sticky;
  }
  return pack_f32_sig(sa, ea, sa == sb ? (ma + mb) : (ma - mb), 55, rm);
}

inline uint32_t f32_mul_core(uint32_t ua, uint32_t ub, Rnd rm) {
  const uint32_t sign = (ua ^ ub) & 0x80000000u, aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u || ab > 0x7F800000u) return kNan;
  if ((aa == 0x7F800000u && ab == 0u) || (aa == 0u && ab == 0x7F800000u)) return kNan;
  if (aa == 0x7F800000u || ab == 0x7F800000u) return sign | 0x7F800000u;
  if (aa == 0u || ab == 0u) return sign;
  const uint32_t er_a = aa >> 23, er_b = ab >> 23;
  const int32_t ea = (er_a ? static_cast<int32_t>(er_a) : 1) - 127;
  const int32_t eb = (er_b ? static_cast<int32_t>(er_b) : 1) - 127;
  const uint64_t ma = er_a ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu);
  const uint64_t mb = er_b ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu);
  return pack_f32_sig(sign, ea + eb, static_cast<unsigned __int128>(ma) * mb, 46, rm);
}

inline uint32_t f32_fma_core(uint32_t ua, uint32_t ub, uint32_t uc, Rnd rm) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu, ac = uc & 0x7FFFFFFFu;
  const uint32_t sp = (ua ^ ub) & 0x80000000u, sc = uc & 0x80000000u;
  if (aa > 0x7F800000u || ab > 0x7F800000u || ac > 0x7F800000u) return kNan;
  const bool pinf = (aa == 0x7F800000u || ab == 0x7F800000u);
  if ((aa == 0x7F800000u && ab == 0u) || (aa == 0u && ab == 0x7F800000u)) return kNan;
  if (pinf && ac == 0x7F800000u && sp != sc) return kNan;
  if (pinf) return sp | 0x7F800000u;
  if (ac == 0x7F800000u) return uc;
  if (aa == 0u || ab == 0u) {
    if (ac == 0u) return (rm == RD ? (sp | sc) : (sp & sc)) & 0x80000000u;
    return uc;
  }
  if (ac == 0u) return f32_mul_core(ua, ub, rm);
  const uint32_t er_a = aa >> 23, er_b = ab >> 23, er_c = ac >> 23;
  int32_t ep = (er_a ? static_cast<int32_t>(er_a) : 1) + (er_b ? static_cast<int32_t>(er_b) : 1) - 254;
  uint64_t ma = er_a ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu);
  uint64_t mb = er_b ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu);
  uint64_t p_raw = ma * mb;
  const int ptop = 63 - __builtin_clzll(p_raw);
  ep += ptop - 46;
  unsigned __int128 mp = static_cast<unsigned __int128>(p_raw) << (110 - ptop); // MSB at bit 110
  int32_t ec = (er_c ? static_cast<int32_t>(er_c) : 1) - 127;
  uint32_t c_raw = er_c ? ((ac & 0x7FFFFFu) | 0x800000u) : (ac & 0x7FFFFFu);
  const int ctop = 31 - __builtin_clz(c_raw);
  ec += ctop - 23;
  unsigned __int128 mc = static_cast<unsigned __int128>(c_raw) << (110 - ctop); // MSB at bit 110
  uint32_t s_big = sp, s_sml = sc;
  int32_t e_big = ep;
  unsigned __int128 m_big = mp, m_sml = mc;
  if (ec > ep || (ec == ep && mc > mp)) {
    s_big = sc; s_sml = sp; e_big = ec; m_big = mc; m_sml = mp;
  }
  const int32_t diff = e_big - (e_big == ep ? ec : ep);
  if (diff >= 111) m_sml = 1;
  else if (diff > 0) {
    const unsigned __int128 sticky = (m_sml & ((static_cast<unsigned __int128>(1) << diff) - 1)) ? 1 : 0;
    m_sml = (m_sml >> diff) | sticky;
  }
  const unsigned __int128 m_res = (s_big == s_sml) ? (m_big + m_sml) : (m_big - m_sml);
  if (m_res == 0) return rm == RD ? 0x80000000u : 0u;
  return pack_f32_sig(s_big, e_big, m_res, 110, rm);
}

inline uint32_t f32_div_core(uint32_t ua, uint32_t ub, Rnd rm) {
  const uint32_t sign = (ua ^ ub) & 0x80000000u, aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u || ab > 0x7F800000u) return kNan;
  if ((aa == 0u && ab == 0u) || (aa == 0x7F800000u && ab == 0x7F800000u)) return kNan;
  if (ab == 0u || aa == 0x7F800000u) return sign | 0x7F800000u;
  if (aa == 0u || ab == 0x7F800000u) return sign;
  const uint32_t er_a = aa >> 23, er_b = ab >> 23;
  int32_t ea = er_a ? static_cast<int32_t>(er_a) - 127 : -126 - (__builtin_clz(aa) - 8);
  uint32_t ma = er_a ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa << (__builtin_clz(aa) - 8));
  int32_t eb = er_b ? static_cast<int32_t>(er_b) - 127 : -126 - (__builtin_clz(ab) - 8);
  uint32_t mb = er_b ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab << (__builtin_clz(ab) - 8));
  int32_t eq = ea - eb;
  uint64_t num = static_cast<uint64_t>(ma) << 25;
  if (ma < mb) { num <<= 1; --eq; }
  if (eq > 127) return overflow_f32(sign, rm);
  const uint64_t q = num / mb, r = num % mb;
  const unsigned __int128 qs = (static_cast<unsigned __int128>(q) << 1) | (r ? 1u : 0u);
  return pack_f32_sig(sign, eq, qs, 26, rm);
}

// Scoped sm_89 binary64 RNE helpers (unsigned __int128 exact, host fesetround()-independent).
constexpr uint64_t kDblIndetSm89 = 0xFFF8000000000000ull;
constexpr uint64_t kDblQuiet = 0x0008000000000000ull;
inline uint64_t dbl_nan_sm89(uint64_t ua, uint64_t ub) {
  if ((ua & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) return ua | kDblQuiet;
  if ((ub & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull) return ub | kDblQuiet;
  return kDblIndetSm89;
}

inline int clz128(unsigned __int128 x) {
  const uint64_t hi = static_cast<uint64_t>(x >> 64), lo = static_cast<uint64_t>(x);
  return hi ? __builtin_clzll(hi) : (64 + __builtin_clzll(lo));
}

inline uint64_t pack_f64_rn(uint64_t sign, int32_t exp_unb, unsigned __int128 m, int frac_bit) {
  if (m == 0) return 0ull;
  const int top = 127 - clz128(m);
  const int32_t e_real = exp_unb + (top - frac_bit);
  if (e_real > 1023) return sign | 0x7FF0000000000000ull;
  const int32_t lsb_exp = (e_real < -1022 ? -1022 : e_real) - 52;
  const int shift = lsb_exp - (exp_unb - frac_bit);
  uint64_t q = 0ull;
  bool up = false;
  if (shift <= 0) {
    q = static_cast<uint64_t>(m << (-shift));
  } else if (shift < 128) {
    q = static_cast<uint64_t>(m >> shift);
    const unsigned __int128 mask = (static_cast<unsigned __int128>(1) << shift) - 1;
    const unsigned __int128 r = m & mask;
    const unsigned __int128 h = static_cast<unsigned __int128>(1) << (shift - 1);
    up = (r > h) || (r == h && (q & 1ull) != 0ull);
  }
  q += up ? 1ull : 0ull;
  const uint64_t biased = static_cast<uint64_t>((e_real < -1022 ? 1 : e_real + 1023) - 1);
  const uint64_t out = (biased << 52) + q;
  if (out >= 0x7FF0000000000000ull) return sign | 0x7FF0000000000000ull;
  return sign | out;
}

inline uint64_t f64_add_sm89(uint64_t ua, uint64_t ub) {
  uint64_t aa = ua & 0x7FFFFFFFFFFFFFFFull, ab = ub & 0x7FFFFFFFFFFFFFFFull;
  if (aa > 0x7FF0000000000000ull || ab > 0x7FF0000000000000ull) return dbl_nan_sm89(ua, ub);
  if (aa == 0x7FF0000000000000ull || ab == 0x7FF0000000000000ull) {
    if (aa == 0x7FF0000000000000ull && ab == 0x7FF0000000000000ull && ((ua ^ ub) >> 63) != 0ull) return kDblIndetSm89;
    return aa == 0x7FF0000000000000ull ? ua : ub;
  }
  if (aa == 0ull && ab == 0ull) return ua & ub;
  if (aa == 0ull) return ub;
  if (ab == 0ull) return ua;
  if (aa == ab && ((ua ^ ub) >> 63) != 0ull) return 0ull;
  if (aa < ab) { uint64_t t = ua; ua = ub; ub = t; t = aa; aa = ab; ab = t; }
  const uint64_t sa = ua & 0x8000000000000000ull, sb = ub & 0x8000000000000000ull;
  const uint64_t ea_r = aa >> 52, eb_r = ab >> 52;
  const int32_t ea = (ea_r ? static_cast<int32_t>(ea_r) : 1) - 1023;
  const int32_t eb = (eb_r ? static_cast<int32_t>(eb_r) : 1) - 1023;
  const unsigned __int128 ma = static_cast<unsigned __int128>(ea_r ? ((aa & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (aa & 0xFFFFFFFFFFFFFull)) << 60;
  unsigned __int128 mb = static_cast<unsigned __int128>(eb_r ? ((ab & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (ab & 0xFFFFFFFFFFFFFull)) << 60;
  const int32_t diff = ea - eb;
  if (diff >= 113) mb = mb ? 1 : 0;
  else if (diff > 0) {
    const unsigned __int128 st = (mb & ((static_cast<unsigned __int128>(1) << diff) - 1)) ? 1 : 0;
    mb = (mb >> diff) | st;
  }
  return pack_f64_rn(sa, ea, sa == sb ? (ma + mb) : (ma - mb), 112);
}

inline uint64_t f64_mul_sm89(uint64_t ua, uint64_t ub) {
  const uint64_t sign = (ua ^ ub) & 0x8000000000000000ull;
  const uint64_t aa = ua & 0x7FFFFFFFFFFFFFFFull, ab = ub & 0x7FFFFFFFFFFFFFFFull;
  if (aa > 0x7FF0000000000000ull || ab > 0x7FF0000000000000ull) return dbl_nan_sm89(ua, ub);
  if ((aa == 0x7FF0000000000000ull && ab == 0ull) || (aa == 0ull && ab == 0x7FF0000000000000ull)) return kDblIndetSm89;
  if (aa == 0x7FF0000000000000ull || ab == 0x7FF0000000000000ull) return sign | 0x7FF0000000000000ull;
  if (aa == 0ull || ab == 0ull) return sign;
  const uint64_t ea_r = aa >> 52, eb_r = ab >> 52;
  const int32_t ea = (ea_r ? static_cast<int32_t>(ea_r) : 1) - 1023;
  const int32_t eb = (eb_r ? static_cast<int32_t>(eb_r) : 1) - 1023;
  const uint64_t ma = ea_r ? ((aa & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (aa & 0xFFFFFFFFFFFFFull);
  const uint64_t mb = eb_r ? ((ab & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (ab & 0xFFFFFFFFFFFFFull);
  return pack_f64_rn(sign, ea + eb, static_cast<unsigned __int128>(ma) * mb, 104);
}

inline uint64_t f64_div_sm89(uint64_t ua, uint64_t ub) {
  const uint64_t sign = (ua ^ ub) & 0x8000000000000000ull;
  const uint64_t aa = ua & 0x7FFFFFFFFFFFFFFFull, ab = ub & 0x7FFFFFFFFFFFFFFFull;
  if (aa > 0x7FF0000000000000ull || ab > 0x7FF0000000000000ull) return dbl_nan_sm89(ua, ub);
  if ((aa == 0ull && ab == 0ull) || (aa == 0x7FF0000000000000ull && ab == 0x7FF0000000000000ull)) return kDblIndetSm89;
  if (ab == 0ull || aa == 0x7FF0000000000000ull) return sign | 0x7FF0000000000000ull;
  if (aa == 0ull || ab == 0x7FF0000000000000ull) return sign;
  const uint64_t ea_r = aa >> 52, eb_r = ab >> 52;
  const int32_t ea = ea_r ? static_cast<int32_t>(ea_r) - 1023 : -1022 - (__builtin_clzll(aa) - 11);
  const uint64_t ma = ea_r ? ((aa & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (aa << (__builtin_clzll(aa) - 11));
  const int32_t eb = eb_r ? static_cast<int32_t>(eb_r) - 1023 : -1022 - (__builtin_clzll(ab) - 11);
  const uint64_t mb = eb_r ? ((ab & 0xFFFFFFFFFFFFFull) | (1ull << 52)) : (ab << (__builtin_clzll(ab) - 11));
  int32_t eq = ea - eb;
  unsigned __int128 num = static_cast<unsigned __int128>(ma) << 54;
  if (ma < mb) { num <<= 1; --eq; }
  if (eq > 1023) return sign | 0x7FF0000000000000ull;
  // Portable exact binary long division (56 quotient bits + sticky remainder)
  uint64_t q = 0ull;
  unsigned __int128 rem = num;
  const unsigned __int128 div = mb;
  for (int i = 55; i >= 0; --i) {
    const unsigned __int128 s = div << i;
    if (rem >= s) { rem -= s; q |= (1ull << i); }
  }
  const unsigned __int128 qs = (static_cast<unsigned __int128>(q) << 1) | (rem ? 1u : 0u);
  return pack_f64_rn(sign, eq, qs, 55);
}

// Generic exact FP16/BF16 lane helpers via exact FP32 intermediates (no double-round/intermediate overflow).
inline uint32_t bf16_to_f32_bits(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  return (u & 0x7FFFFFFFu) > 0x7F800000u ? kNan : u;
}
inline uint32_t f16_to_f32_bits(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 31u) return m ? kNan : (sign | 0x7F800000u);
  if (e == 0u) {
    if (m == 0u) return sign;
    int ex = -14; uint32_t mm = m;
    while (mm < 1024u) { mm <<= 1; --ex; }
    return sign | (static_cast<uint32_t>(ex + 127) << 23) | ((mm - 1024u) << 13);
  }
  return sign | ((e + 112u) << 23) | (m << 13);
}

// Exact binary16/bfloat16 single-rounding FMA through exact 128-bit f32_fma_core -> pack_*_rn_from_f32?
// Wait: f32_fma_core can round to 24 bits before FP16 (10b)/BF16 (7b) -> use direct round-to-odd in FP32!
inline uint32_t f32_fma_odd_for_narrow(uint32_t ua, uint32_t ub, uint32_t uc) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu, ac = uc & 0x7FFFFFFFu;
  const uint32_t sp = (ua ^ ub) & 0x80000000u, sc = uc & 0x80000000u;
  if (aa > 0x7F800000u || ab > 0x7F800000u || ac > 0x7F800000u) return kNan;
  const bool pinf = (aa == 0x7F800000u || ab == 0x7F800000u);
  if ((aa == 0x7F800000u && ab == 0u) || (aa == 0u && ab == 0x7F800000u)) return kNan;
  if (pinf && ac == 0x7F800000u && sp != sc) return kNan;
  if (pinf) return sp | 0x7F800000u;
  if (ac == 0x7F800000u) return uc;
  if (aa == 0u || ab == 0u) return ac == 0u ? (sp & sc) : uc;
  if (ac == 0u) return f32_mul_core(ua, ub, RN);
  const uint32_t er_a = aa >> 23, er_b = ab >> 23, er_c = ac >> 23;
  int32_t ep = (er_a ? static_cast<int32_t>(er_a) : 1) + (er_b ? static_cast<int32_t>(er_b) : 1) - 254;
  uint64_t p_raw = static_cast<uint64_t>(er_a ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu)) *
                   static_cast<uint64_t>(er_b ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu));
  const int ptop = 63 - __builtin_clzll(p_raw);
  ep += ptop - 46;
  unsigned __int128 mp = static_cast<unsigned __int128>(p_raw) << (110 - ptop);
  int32_t ec = (er_c ? static_cast<int32_t>(er_c) : 1) - 127;
  uint32_t c_raw = er_c ? ((ac & 0x7FFFFFu) | 0x800000u) : (ac & 0x7FFFFFu);
  const int ctop = 31 - __builtin_clz(c_raw);
  ec += ctop - 23;
  unsigned __int128 mc = static_cast<unsigned __int128>(c_raw) << (110 - ctop);
  uint32_t s_big = sp, s_sml = sc; int32_t e_big = ep; unsigned __int128 m_big = mp, m_sml = mc;
  if (ec > ep || (ec == ep && mc > mp)) { s_big = sc; s_sml = sp; e_big = ec; m_big = mc; m_sml = mp; }
  const int32_t diff = e_big - (e_big == ep ? ec : ep);
  if (diff >= 111) m_sml = 1;
  else if (diff > 0) {
    const unsigned __int128 st = (m_sml & ((static_cast<unsigned __int128>(1) << diff) - 1)) ? 1 : 0;
    m_sml = (m_sml >> diff) | st;
  }
  const unsigned __int128 m_res = (s_big == s_sml) ? (m_big + m_sml) : (m_big - m_sml);
  if (m_res == 0) return 0u;
  // Pack to FP32 with round-to-odd so subsequent RNE to FP16/BF16 has zero double-rounding.
  const int top = 127 - clz128(m_res);
  const int32_t e_real = e_big + (top - 110);
  if (e_real > 127) return s_big | 0x7F800000u;
  const int shift = (e_real < -126 ? -126 : e_real) - 23 - (e_big - 110);
  uint64_t q = 0ull; bool lost = false;
  if (shift <= 0) q = static_cast<uint64_t>(m_res << (-shift));
  else if (shift >= 128) { q = 0ull; lost = true; }
  else {
    q = static_cast<uint64_t>(m_res >> shift);
    lost = (m_res & ((static_cast<unsigned __int128>(1) << shift) - 1)) != 0;
  }
  if (lost) q |= 1ull;
  const uint32_t out = (static_cast<uint32_t>((e_real < -126 ? 1 : e_real + 127) - 1) << 23) + static_cast<uint32_t>(q);
  return out >= 0x7F800000u ? (s_big | 0x7F800000u) : (s_big | out);
}

inline uint16_t maxnum_16(uint16_t a, uint16_t b, uint16_t exp_mask) {
  const bool na = (a & 0x7FFFu) > exp_mask, nb = (b & 0x7FFFu) > exp_mask;
  if (na && nb) return 0x7FFFu;
  if (na) return b;
  if (nb) return a;
  if (((a | b) & 0x7FFFu) == 0u) return (a & b) & 0x8000u;
  const bool sa = (a & 0x8000u) != 0u, sb = (b & 0x8000u) != 0u;
  if (sa != sb) return sa ? b : a;
  return sa ? ((a & 0x7FFFu) < (b & 0x7FFFu) ? a : b) : ((a & 0x7FFFu) >= (b & 0x7FFFu) ? a : b);
}

inline uint16_t minnum_16(uint16_t a, uint16_t b, uint16_t exp_mask) {
  const bool na = (a & 0x7FFFu) > exp_mask, nb = (b & 0x7FFFu) > exp_mask;
  if (na && nb) return 0x7FFFu;
  if (na) return b;
  if (nb) return a;
  if (((a | b) & 0x7FFFu) == 0u) return (a | b) & 0x8000u;
  const bool sa = (a & 0x8000u) != 0u, sb = (b & 0x8000u) != 0u;
  if (sa != sb) return sa ? a : b;
  return sa ? ((a & 0x7FFFu) >= (b & 0x7FFFu) ? a : b) : ((a & 0x7FFFu) < (b & 0x7FFFu) ? a : b);
}

inline uint32_t ftz_f32(uint32_t u) {
  const uint32_t a = u & 0x7FFFFFFFu;
  return (a > 0u && a < 0x00800000u) ? (u & 0x80000000u) : u;
}

inline uint32_t f64_to_f32_rn(double d) {
  const uint64_t u = bits<uint64_t>(d);
  const uint32_t sign = static_cast<uint32_t>(u >> 32) & 0x80000000u;
  const uint64_t a = u & 0x7FFFFFFFFFFFFFFFull;
  if (a > 0x7FF0000000000000ull) return kNan;
  if (a == 0x7FF0000000000000ull) return sign | 0x7F800000u;
  if (a == 0ull) return sign;
  const int32_t e = static_cast<int32_t>(a >> 52) - 1023;
  if (e > 127) return sign | 0x7F800000u;
  const uint64_t m = (a & 0xFFFFFFFFFFFFFull) | (1ull << 52);
  if (e >= -126) {
    const uint64_t q = m >> 29, rem = m & ((1ull << 29) - 1ull), half = 1ull << 28;
    const uint64_t r = q + ((rem > half || (rem == half && (q & 1ull) != 0ull)) ? 1ull : 0ull);
    const uint32_t out = (static_cast<uint32_t>(e + 126) << 23) + static_cast<uint32_t>(r);
    return out >= 0x7F800000u ? (sign | 0x7F800000u) : (sign | out);
  }
  const int32_t sh = -97 - e;
  if (sh > 53) return sign;
  if (sh == 53) return sign | (m > (1ull << 52) ? 1u : 0u);
  const uint64_t q = m >> sh, rem = m & ((1ull << sh) - 1ull), half = 1ull << (sh - 1);
  return sign | static_cast<uint32_t>(q + ((rem > half || (rem == half && (q & 1ull) != 0ull)) ? 1ull : 0ull));
}

}  // namespace detail

// Part A: Conversions
inline uint16_t cvt_e4m3x2_rn_satfinite(float hi, float lo) {
  return static_cast<uint16_t>(detail::pack_e4m3_rn_sat(bits<uint32_t>(lo)) |
                               (static_cast<uint16_t>(detail::pack_e4m3_rn_sat(bits<uint32_t>(hi))) << 8));
}
inline uint16_t cvt_e5m2x2_rn_satfinite(float hi, float lo) {
  return static_cast<uint16_t>(detail::pack_e5m2_rn_sat(bits<uint32_t>(lo)) |
                               (static_cast<uint16_t>(detail::pack_e5m2_rn_sat(bits<uint32_t>(hi))) << 8));
}
inline uint16_t cvt_e4m3x2_rn_satfinite_f16x2(uint32_t h2) {
  const uint32_t lo = detail::f16_to_f32_bits(static_cast<uint16_t>(h2 & 0xFFFFu));
  const uint32_t hi = detail::f16_to_f32_bits(static_cast<uint16_t>(h2 >> 16));
  return static_cast<uint16_t>(detail::pack_e4m3_rn_sat(lo) | (static_cast<uint16_t>(detail::pack_e4m3_rn_sat(hi)) << 8));
}
inline uint16_t cvt_e5m2x2_rn_satfinite_f16x2(uint32_t h2) {
  const uint32_t lo = detail::f16_to_f32_bits(static_cast<uint16_t>(h2 & 0xFFFFu));
  const uint32_t hi = detail::f16_to_f32_bits(static_cast<uint16_t>(h2 >> 16));
  return static_cast<uint16_t>(detail::pack_e5m2_rn_sat(lo) | (static_cast<uint16_t>(detail::pack_e5m2_rn_sat(hi)) << 8));
}
inline uint32_t e4m3x2_to_f16x2(uint16_t p) {
  return uint32_t(detail::e4m3_to_f16_one(uint8_t(p & 0xFFu))) | (uint32_t(detail::e4m3_to_f16_one(uint8_t(p >> 8))) << 16);
}
inline uint32_t e5m2x2_to_f16x2(uint16_t p) {
  return uint32_t(detail::e5m2_to_f16_one(uint8_t(p & 0xFFu))) | (uint32_t(detail::e5m2_to_f16_one(uint8_t(p >> 8))) << 16);
}
inline uint32_t e4m3x2_to_bf16x2(uint16_t p) {
  const uint32_t h2 = e4m3x2_to_f16x2(p);
  const uint32_t lo = detail::pack_bf16_rn_from_f32(detail::f16_to_f32_bits(uint16_t(h2 & 0xFFFFu)));
  const uint32_t hi = detail::pack_bf16_rn_from_f32(detail::f16_to_f32_bits(uint16_t(h2 >> 16)));
  return lo | (hi << 16);
}
inline uint32_t e5m2x2_to_bf16x2(uint16_t p) {
  const uint32_t h2 = e5m2x2_to_f16x2(p);
  const uint32_t lo = detail::pack_bf16_rn_from_f32(detail::f16_to_f32_bits(uint16_t(h2 & 0xFFFFu)));
  const uint32_t hi = detail::pack_bf16_rn_from_f32(detail::f16_to_f32_bits(uint16_t(h2 >> 16)));
  return lo | (hi << 16);
}
inline uint32_t cvt_rn_f16x2_f32(float hi, float lo) {
  return uint32_t(detail::pack_fp16_rn_from_f32(bits<uint32_t>(lo))) |
         (uint32_t(detail::pack_fp16_rn_from_f32(bits<uint32_t>(hi))) << 16);
}
inline uint32_t cvt_rn_bf16x2_f32(float hi, float lo) {
  return uint32_t(detail::pack_bf16_rn_from_f32(bits<uint32_t>(lo))) |
         (uint32_t(detail::pack_bf16_rn_from_f32(bits<uint32_t>(hi))) << 16);
}

// Part B: FP32 rounding modes (RN/RZ/RU/RD)
inline float fadd_rn(float a, float b) { return bits<float>(detail::f32_add_core(bits<uint32_t>(a), bits<uint32_t>(b), RN)); }
inline float fadd_rz(float a, float b) { return bits<float>(detail::f32_add_core(bits<uint32_t>(a), bits<uint32_t>(b), RZ)); }
inline float fadd_ru(float a, float b) { return bits<float>(detail::f32_add_core(bits<uint32_t>(a), bits<uint32_t>(b), RU)); }
inline float fadd_rd(float a, float b) { return bits<float>(detail::f32_add_core(bits<uint32_t>(a), bits<uint32_t>(b), RD)); }
inline float fmul_rn(float a, float b) { return bits<float>(detail::f32_mul_core(bits<uint32_t>(a), bits<uint32_t>(b), RN)); }
inline float fmul_rz(float a, float b) { return bits<float>(detail::f32_mul_core(bits<uint32_t>(a), bits<uint32_t>(b), RZ)); }
inline float fmul_ru(float a, float b) { return bits<float>(detail::f32_mul_core(bits<uint32_t>(a), bits<uint32_t>(b), RU)); }
inline float fmul_rd(float a, float b) { return bits<float>(detail::f32_mul_core(bits<uint32_t>(a), bits<uint32_t>(b), RD)); }
inline float fmaf_rn(float a, float b, float c) { return bits<float>(detail::f32_fma_core(bits<uint32_t>(a), bits<uint32_t>(b), bits<uint32_t>(c), RN)); }
inline float fmaf_rz(float a, float b, float c) { return bits<float>(detail::f32_fma_core(bits<uint32_t>(a), bits<uint32_t>(b), bits<uint32_t>(c), RZ)); }
inline float fmaf_ru(float a, float b, float c) { return bits<float>(detail::f32_fma_core(bits<uint32_t>(a), bits<uint32_t>(b), bits<uint32_t>(c), RU)); }
inline float fmaf_rd(float a, float b, float c) { return bits<float>(detail::f32_fma_core(bits<uint32_t>(a), bits<uint32_t>(b), bits<uint32_t>(c), RD)); }
inline float fdiv_rn(float a, float b) { return bits<float>(detail::f32_div_core(bits<uint32_t>(a), bits<uint32_t>(b), RN)); }
inline float fdiv_rz(float a, float b) { return bits<float>(detail::f32_div_core(bits<uint32_t>(a), bits<uint32_t>(b), RZ)); }
inline float fdiv_ru(float a, float b) { return bits<float>(detail::f32_div_core(bits<uint32_t>(a), bits<uint32_t>(b), RU)); }
inline float fdiv_rd(float a, float b) { return bits<float>(detail::f32_div_core(bits<uint32_t>(a), bits<uint32_t>(b), RD)); }

// Part C: Scoped sm_89 binary64 RN profile
inline double dadd_rn_sm89(double a, double b) { return bits<double>(detail::f64_add_sm89(bits<uint64_t>(a), bits<uint64_t>(b))); }
inline double dsub_rn_sm89(double a, double b) {
  const uint64_t ua = bits<uint64_t>(a), ub = bits<uint64_t>(b);
  if ((ua & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull ||
      (ub & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull)
    return bits<double>(detail::dbl_nan_sm89(ua, ub));
  return bits<double>(detail::f64_add_sm89(ua, ub ^ 0x8000000000000000ull));
}
inline double dmul_rn_sm89(double a, double b) { return bits<double>(detail::f64_mul_sm89(bits<uint64_t>(a), bits<uint64_t>(b))); }
inline double ddiv_rn_sm89(double a, double b) { return bits<double>(detail::f64_div_sm89(bits<uint64_t>(a), bits<uint64_t>(b))); }

// Part D: half2 / bf162 arithmetic & extrema
inline uint32_t hadd2(uint32_t a, uint32_t b) {
  const uint32_t lo = detail::pack_fp16_rn_from_f32(detail::f32_add_core(detail::f16_to_f32_bits(uint16_t(a)), detail::f16_to_f32_bits(uint16_t(b)), RN));
  const uint32_t hi = detail::pack_fp16_rn_from_f32(detail::f32_add_core(detail::f16_to_f32_bits(uint16_t(a >> 16)), detail::f16_to_f32_bits(uint16_t(b >> 16)), RN));
  return lo | (hi << 16);
}
inline uint32_t hmul2(uint32_t a, uint32_t b) {
  const uint32_t lo = detail::pack_fp16_rn_from_f32(detail::f32_mul_core(detail::f16_to_f32_bits(uint16_t(a)), detail::f16_to_f32_bits(uint16_t(b)), RN));
  const uint32_t hi = detail::pack_fp16_rn_from_f32(detail::f32_mul_core(detail::f16_to_f32_bits(uint16_t(a >> 16)), detail::f16_to_f32_bits(uint16_t(b >> 16)), RN));
  return lo | (hi << 16);
}
inline uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  const uint32_t lo = detail::pack_fp16_rn_from_f32(detail::f32_fma_odd_for_narrow(detail::f16_to_f32_bits(uint16_t(a)), detail::f16_to_f32_bits(uint16_t(b)), detail::f16_to_f32_bits(uint16_t(c))));
  const uint32_t hi = detail::pack_fp16_rn_from_f32(detail::f32_fma_odd_for_narrow(detail::f16_to_f32_bits(uint16_t(a >> 16)), detail::f16_to_f32_bits(uint16_t(b >> 16)), detail::f16_to_f32_bits(uint16_t(c >> 16))));
  return lo | (hi << 16);
}
inline uint16_t hmax(uint16_t a, uint16_t b) { return detail::maxnum_16(a, b, 0x7C00u); }
inline uint16_t hmin(uint16_t a, uint16_t b) { return detail::minnum_16(a, b, 0x7C00u); }
inline uint32_t hmax2(uint32_t a, uint32_t b) {
  return uint32_t(hmax(uint16_t(a), uint16_t(b))) | (uint32_t(hmax(uint16_t(a >> 16), uint16_t(b >> 16))) << 16);
}
inline uint32_t hmin2(uint32_t a, uint32_t b) {
  return uint32_t(hmin(uint16_t(a), uint16_t(b))) | (uint32_t(hmin(uint16_t(a >> 16), uint16_t(b >> 16))) << 16);
}

inline uint32_t bf162_add(uint32_t a, uint32_t b) {
  const uint32_t lo = detail::pack_bf16_rn_from_f32(detail::f32_add_core(detail::bf16_to_f32_bits(uint16_t(a)), detail::bf16_to_f32_bits(uint16_t(b)), RN));
  const uint32_t hi = detail::pack_bf16_rn_from_f32(detail::f32_add_core(detail::bf16_to_f32_bits(uint16_t(a >> 16)), detail::bf16_to_f32_bits(uint16_t(b >> 16)), RN));
  return lo | (hi << 16);
}
inline uint32_t bf162_mul(uint32_t a, uint32_t b) {
  const uint32_t lo = detail::pack_bf16_rn_from_f32(detail::f32_mul_core(detail::bf16_to_f32_bits(uint16_t(a)), detail::bf16_to_f32_bits(uint16_t(b)), RN));
  const uint32_t hi = detail::pack_bf16_rn_from_f32(detail::f32_mul_core(detail::bf16_to_f32_bits(uint16_t(a >> 16)), detail::bf16_to_f32_bits(uint16_t(b >> 16)), RN));
  return lo | (hi << 16);
}
inline uint32_t bf162_fma(uint32_t a, uint32_t b, uint32_t c) {
  const uint32_t lo = detail::pack_bf16_rn_from_f32(detail::f32_fma_odd_for_narrow(detail::bf16_to_f32_bits(uint16_t(a)), detail::bf16_to_f32_bits(uint16_t(b)), detail::bf16_to_f32_bits(uint16_t(c))));
  const uint32_t hi = detail::pack_bf16_rn_from_f32(detail::f32_fma_odd_for_narrow(detail::bf16_to_f32_bits(uint16_t(a >> 16)), detail::bf16_to_f32_bits(uint16_t(b >> 16)), detail::bf16_to_f32_bits(uint16_t(c >> 16))));
  return lo | (hi << 16);
}
inline uint16_t bf16_max(uint16_t a, uint16_t b) { return detail::maxnum_16(a, b, 0x7F80u); }
inline uint16_t bf16_min(uint16_t a, uint16_t b) { return detail::minnum_16(a, b, 0x7F80u); }
inline uint32_t bf162_max(uint32_t a, uint32_t b) {
  return uint32_t(bf16_max(uint16_t(a), uint16_t(b))) | (uint32_t(bf16_max(uint16_t(a >> 16), uint16_t(b >> 16))) << 16);
}
inline uint32_t bf162_min(uint32_t a, uint32_t b) {
  return uint32_t(bf16_min(uint16_t(a), uint16_t(b))) | (uint32_t(bf16_min(uint16_t(a >> 16), uint16_t(b >> 16))) << 16);
}

// Part D: SFU MUFU approximations (exact sm_89 special/FTZ contract; sin/cos model FMUL.RZ by 0x3e22f983).
inline float ex2_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return 1.0f;
  if (a == 0x7F800000u) return (u & 0x80000000u) ? 0.0f : bits<float>(0x7F800000u);
  return bits<float>(detail::ftz_f32(detail::f64_to_f32_rn(exp2(static_cast<double>(bits<float>(u))))));
}
inline float lg2_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return bits<float>(0xFF800000u);
  if (u & 0x80000000u) return bits<float>(kNan);
  if (a == 0x7F800000u) return bits<float>(0x7F800000u);
  return bits<float>(detail::f64_to_f32_rn(log2(static_cast<double>(bits<float>(u)))));
}
inline float rcp_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu, s = u & 0x80000000u;
  if (a > 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return bits<float>(s | 0x7F800000u);
  if (a == 0x7F800000u) return bits<float>(s);
  return bits<float>(detail::ftz_f32(detail::f64_to_f32_rn(1.0 / static_cast<double>(bits<float>(u)))));
}
inline float rsqrt_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu, s = u & 0x80000000u;
  if (a > 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return bits<float>(s | 0x7F800000u);
  if (s != 0u) return bits<float>(kNan);
  if (a == 0x7F800000u) return 0.0f;
  return bits<float>(detail::ftz_f32(detail::f64_to_f32_rn(1.0 / sqrt(static_cast<double>(bits<float>(u))))));
}
inline float sin_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu, s = u & 0x80000000u;
  if (a >= 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return bits<float>(s);
  // Matches sm_89 SASS: FMUL.RZ R, x, 0x3e22f983 (1/(2*pi)) with FTZ before MUFU.SIN; overflow returns +/-0.
  const uint32_t tu = detail::ftz_f32(detail::f32_mul_core(u, 0x3E22F983u, RZ));
  if ((tu & 0x7F800000u) == 0x7F800000u) return bits<float>(s);
  const double t = static_cast<double>(bits<float>(tu));
  const double frac = t - floor(t);
  if (frac == 0.0) return bits<float>(s);
  return bits<float>(detail::ftz_f32(detail::f64_to_f32_rn(sin(frac * 6.2831853071795864769))));
}
inline float cos_approx_ftz(float x) {
  const uint32_t u = detail::ftz_f32(bits<uint32_t>(x)), a = u & 0x7FFFFFFFu;
  if (a >= 0x7F800000u) return bits<float>(kNan);
  if (a == 0u) return 1.0f;
  const uint32_t tu = detail::ftz_f32(detail::f32_mul_core(u, 0x3E22F983u, RZ));
  if ((tu & 0x7F800000u) == 0x7F800000u) return 1.0f;
  const double t = static_cast<double>(bits<float>(tu));
  const double frac = t - floor(t);
  return bits<float>(detail::ftz_f32(detail::f64_to_f32_rn(cos(frac * 6.2831853071795864769))));
}
inline float tanh_approx(float x) {
  const uint32_t u = bits<uint32_t>(x), a = u & 0x7FFFFFFFu, s = u & 0x80000000u;
  if (a > 0x7F800000u) return bits<float>(kNan);
  if (a == 0x7F800000u) return bits<float>(s | 0x3F800000u);
  if (a < 0x00800000u) return x;  // tanh.approx.f32 is non-FTZ: subnormals pass through unchanged
  return bits<float>(detail::f64_to_f32_rn(tanh(static_cast<double>(x))));
}

}  // namespace ops_ada
}  // namespace emu

#endif
