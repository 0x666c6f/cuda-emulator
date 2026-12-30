/* How the texels of all samples become one number, by the rule of a GB10, or with a fault: a part of aniso_blend.cpp and aniso_cube.cpp. */
#pragma once
#include "aniso_places.h"

namespace fixture {
#include "aniso_blend.h"
}
enum BlendFault { BLENDED, EACH_ROUNDED, TIE_DOWN, ONE_AT_A_TIME, ALL_AT_ONCE, SRGB_BY_TWO, ONE_GROUP, THREE_BITS, CODES, NO_FLOOR, NEXT_FIRST, IN_TURNS, EACH_LEVEL_ROUNDED, WRONG_LEVEL, SRGB_ACROSS, ADDRESSES_SWAPPED, WRONG_FACE, BLEND_FAULTS };
constexpr int kNone = -10000;

struct Texels { // of one channel
  uint32_t raw[4];
};
/* Normalised integers: an exact sum, then 16 bits with a tie up; the signed eight-bit ones are widened after it. */
static uint32_t fixed(int format, const std::vector<Tap>& taps, const std::vector<Texels>& texels, int fault) {
  const int n = fixture::bits_of(format);
  const bool sign = format == fixture::SNORM8 || format == fixture::SNORM16;
  int64_t sum = 0;
  for (size_t t = 0; t < taps.size(); t++)
    for (int i = 0; i < 4; i++) {
      const uint32_t raw = texels[t].raw[i];
      const int64_t v = sign ? int64_t(int32_t(raw << (32 - n)) >> (32 - n)) : int64_t(n == 8 ? raw * 257 : raw);
      sum += v * int64_t(taps[t].weight[i]);
    }
  const int half = fault == TIE_DOWN ? 1 : 0;
  if (sign && n == 8) sum = (sum * 129 + (sum >> 14) * 64 + 256 - half) >> 9;
  else sum = (sum + 512 - half) >> 10;
  const double top = sign ? 32767 : 65535;
  return bits<uint32_t>(float(std::max(double(sum), -top) / top));
}
/* Floating-point texels and the colors of sRGB. As in emu/texture.cpp: in a group the texels are cut four bits under the last one of the
 * largest, sRGB without the four; the groups are added in digits of base 16, two at a time. For sRGB they are four at a
 * time, but not across levels, and no digit under 2^-22 is kept. */
static uint32_t floating(int format, const std::vector<Tap>& taps, const std::vector<Texels>& texels, int fault) {
  const bool curve = fixture::is_srgb(format), half = fixture::bits_of(format) == 16;
  const int guard = curve ? 0 : fault == THREE_BITS ? 3 : 4, bias = curve ? 134 : half ? 137 : 150;
  bool nan = false, plus = false, minus = false, negative = true;
  std::vector<int64_t> sum(taps.size());
  std::vector<int> top(taps.size(), kNone);
  std::vector<int64_t> m(4 * taps.size());
  std::vector<int> e(4 * taps.size(), kNone);
  for (size_t t = 0; t < taps.size(); t++)
    for (int i = 0; i < 4; i++) {
      if (!taps[t].there[i]) continue;
      const uint32_t raw = texels[t].raw[i], weight = taps[t].weight[i];
      int64_t& of = m[4 * t + i];
      int& at = e[4 * t + i];
      if (curve) {
        const int next = below_a_binade(raw);
        const uint32_t v = linear_from_srgb(raw);
        if (!v || !weight) continue;
        of = (int64_t(v >> 16 & 0x7Fu) | 0x80) >> next, at = int(v >> 23) - bias + next;
      } else {
        const uint32_t exp = half ? raw >> 10 & 31u : raw >> 23 & 255u, frac = half ? raw & 1023u : raw & 0x7FFFFFu, sign = half ? raw >> 15 : raw >> 31;
        negative &= sign;
        if (exp == (half ? 31u : 255u)) {
          (frac ? nan : sign ? minus : plus) = true;
          continue;
        }
        if (!weight || (!exp && (!half || !frac))) continue;
        of = half ? (exp ? frac | 1024u : frac) : frac | 0x800000u;
        if (sign) of = -of;
        at = half ? (exp ? int(exp) : 1) - 25 : int(exp) - 150;
      }
      top[t] = std::max(top[t], at);
    }
  if (nan || (plus && minus)) return half ? 0x7FFFE000u : 0x7FFFFFFFu;
  if (plus || minus) return plus ? 0x7F800000u : 0xFF800000u;
  if (fault == ONE_GROUP) std::fill(top.begin(), top.end(), *std::max_element(top.begin(), top.end()));
  for (size_t t = 0; t < taps.size(); t++)
    for (int i = 0; i < 4; i++) {
      const int64_t v = m[4 * t + i];
      if (!v) continue;
      const int cut = top[t] - guard - e[4 * t + i];
      const int64_t a = cut <= 0 ? llabs(v) << -cut : cut > 62 ? 0 : llabs(v) >> cut;
      sum[t] += (v < 0 ? -a : a) * int64_t(taps[t].weight[i]);
    }
  const auto shifted = [](int64_t v, int down) { return down >= 0 ? v >> std::min(down, 63) : v * (int64_t(1) << -down); };
  const size_t step = fault == ONE_AT_A_TIME ? 1 : fault == ALL_AT_ONCE ? taps.size() : curve && fault != SRGB_BY_TWO ? 4 : 2;
  int64_t total = 0;
  int unit = kNone;
  for (size_t first = 0, end; first < taps.size(); first = end) {
    int next = unit;
    end = std::min(first + step, taps.size());
    while (curve && fault != SRGB_ACROSS && taps[end - 1].level != taps[first].level) end--;
    for (size_t t = first; t < end; t++)
      if (top[t] != kNone) next = std::max({next, ((top[t] + bias) & ~3) - 127 - (curve ? 15 : half ? 22 : 35), curve && fault != NO_FLOOR ? -22 : kNone});
    total = shifted(total, next - unit), unit = next;
    for (size_t t = first; t < end; t++)
      if (top[t] != kNone) total += shifted(sum[t], unit - (top[t] - guard - 10));
  }
  if (total == 0) return negative && !curve ? 0x80000000u : 0;
  const uint32_t sign = total < 0 ? 0x80000000u : 0;
  const Rounded r = round_away(uint64_t(llabs(total)) - (fault == TIE_DOWN), unit, half || curve ? 11 : 24, half || curve ? -24 : -149);
  const double v = ldexp(double(r.m), r.e);
  if (half && v >= 65536.0) return sign | 0x7F800000u;
  if (!half && v < 0x1p-126) return sign;
  return sign | bits<uint32_t>(float(v));
}
static uint32_t blended(int format, int channel, const std::vector<Tap>& taps, const std::vector<Texels>& texels, int fault) {
  if (fault == EACH_ROUNDED) { // each sample by itself, and then their mean by the weights, as filtering in a shader has it
    float sum = 0;
    for (size_t t = 0; t < taps.size(); t++) {
      Tap one = taps[t];
      const uint32_t whole = one.weight[0] + one.weight[1] + one.weight[2] + one.weight[3];
      if (!whole) continue;
      for (uint32_t& w : one.weight) w = w * 1024 / whole;
      sum += bits<float>(blended(format, channel, {one}, {texels[t]}, BLENDED)) * (float(whole) / 1024);
    }
    return bits<uint32_t>(sum);
  }
  if (fault == EACH_LEVEL_ROUNDED && taps.front().level != taps.back().level) { // one level, then the other, and their mean by the shares
    float sum = 0;
    for (int level = taps[0].level; level <= taps.back().level; level++) {
      std::vector<Tap> some;
      std::vector<Texels> theirs;
      uint32_t whole = 0;
      for (size_t t = 0; t < taps.size(); t++)
        if (taps[t].level == level) {
          some.push_back(taps[t]), theirs.push_back(texels[t]);
          for (const uint32_t w : taps[t].weight) whole += w;
        }
      for (Tap& tap : some)
        for (uint32_t& w : tap.weight) w = w * 1024 / whole;
      sum += bits<float>(blended(format, channel, some, theirs, BLENDED)) * (float(whole) / 1024);
    }
    return bits<uint32_t>(sum);
  }
  const bool curve = fixture::is_srgb(format) && channel < 3 && fault != CODES;
  return fixture::is_float(format) || curve ? floating(format, taps, texels, fault) : fixed(fixture::is_srgb(format) ? int(fixture::UNORM8) : format, taps, texels, fault);
}
