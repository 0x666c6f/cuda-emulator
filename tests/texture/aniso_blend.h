// The texels of aniso_blend.cu and of its replay on the CPU, aniso_blend.cpp: any value, unlike beside each other. The reads are those of
// aniso_samples.h, whose samples are known.
#pragma once
enum Format { UNORM8, UNORM16, SNORM8, SNORM16, SRGB8, HALF, FLOAT, HALF_SPECIAL, FLOAT_SPECIAL, SRGB8_DARK, FORMATS };
const char* const kFormats[] = {"unorm8", "unorm16", "snorm8", "snorm16", "srgb8", "half", "float", "half_special", "float_special", "srgb8_dark"};
#ifdef ANISO_LEVELS
constexpr bool kBetween = true; // a linear filter between levels
#else
constexpr bool kBetween = false;
#endif
#ifdef ANISO_EDGES
const unsigned kBlendLimits[] = {2, 6, 16};
enum Address { MIRROR, BORDER };
struct Way {
  const char* name;
  Address in[2]; // x and y
};
const Way kWays[] = {{"mirror", {MIRROR, MIRROR}}, {"border", {BORDER, BORDER}}, {"mirror_border", {MIRROR, BORDER}}, {"border_mirror", {BORDER, MIRROR}}};
#else
const unsigned kBlendLimits[] = {2, 4, 6, 10, 16};
enum Address { CLAMP, WRAP };
struct Way {
  const char* name;
  Address in[2];
};
const Way kWays[] = {{"clamp", {CLAMP, CLAMP}}, {"wrap", {WRAP, WRAP}}};
#endif
constexpr int kWayCount = 2 * sizeof kWays / sizeof kWays[0]; // each without a filter between texels, and with one
const float kBorderColor[4] = {0.7f, -0.35f, 1.9f, 0.04f};

inline bool is_srgb(int format) { return format == SRGB8 || format == SRGB8_DARK; }
inline bool is_float(int format) { return format >= HALF && format <= FLOAT_SPECIAL; }
inline int bits_of(int format) { return format == UNORM8 || format == SNORM8 || is_srgb(format) ? 8 : format == FLOAT || format == FLOAT_SPECIAL ? 32 : 16; }
inline unsigned mix(unsigned a) {
  a ^= a >> 16, a *= 0x7FEB352Du, a ^= a >> 15, a *= 0x846CA68Bu;
  return a ^ a >> 16;
}
/* The bits of a channel. Floating-point texels have both signs and exponents far apart. One in 64 of the special ones is each of an infinity,
 * a NaN, and one in 16 each of a zero and a subnormal. */
inline unsigned raw_texel(int format, int level, int x, int y, int z, int channel) {
  const unsigned r = mix(mix(mix((unsigned)(x + 4096 * y)) + (unsigned)(channel + 4 * z + 64 * level)) + (unsigned)format * 977u + ANISO_SEED), more = mix(r);
  const int width = bits_of(format);
  if (format == SRGB8_DARK) return r >> 8 & 3u ? r & 7u : r & 31u; // where the last digits that are kept show
  if (format < HALF) return r & ((1u << width) - 1);
  const bool wide = width == 32;
  const unsigned sign = r & (wide ? 0x80000000u : 0x8000u), fraction = r & (wide ? 0x7FFFFFu : 0x3FFu);
  const int digits = wide ? 23 : 10;
  if (format == HALF_SPECIAL || format == FLOAT_SPECIAL) {
    const unsigned kind = more >> 16 & 63u, top = wide ? 255u : 31u;
    if (kind == 0) return sign | top << digits;
    if (kind == 1) return sign | top << digits | fraction | 1u;
    if (kind < 6) return sign;
    if (kind < 10) return sign | fraction;
  }
  return sign | (wide ? 115 + more % 24 : 8 + more % 16) << digits | fraction;
}
