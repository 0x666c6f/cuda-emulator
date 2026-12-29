/* texture.cpp — CUDA arrays, texture objects and what a read of one gives. */
#include "texture.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "arith.h"

namespace emu {
[[noreturn]] void stop(const char* what);
}

struct cudaArray {
  cudaChannelFormatDesc desc;
  cudaExtent extent; // as the call gave it: a height of 0 is a 1D array
  unsigned flags;
  uint32_t channels, bits;
  std::vector<unsigned char> bytes;
  bool of_mipmap = false;

  size_t texel() const { return channels * (bits / 8); }
  uint32_t width() const { return uint32_t(extent.width); }
  uint32_t height() const { return uint32_t(std::max<size_t>(extent.height, 1)); }
  uint32_t depth() const { return uint32_t(std::max<size_t>(extent.depth, 1)); }
};
struct cudaMipmappedArray {
  std::vector<std::unique_ptr<cudaArray>> levels;
};

namespace emu {
namespace {

/* ---- formats ------------------------------------------------------------------------------------------- */

enum class Class { F32, F16, Unorm, Snorm, Raw, RawSigned };

struct Format {
  uint32_t channels = 0, bits = 0;
  Class kind = Class::Raw;
};
bool format_of(const cudaChannelFormatDesc& d, uint32_t* channels, uint32_t* bits) {
  const int n[4] = {d.x, d.y, d.z, d.w};
  *channels = 0;
  while (*channels < 4 && n[*channels] > 0) ++*channels;
  for (uint32_t i = *channels; i < 4; i++)
    if (n[i]) return false;
  for (uint32_t i = 1; i < *channels; i++)
    if (n[i] != n[0]) return false;
  *bits = uint32_t(n[0]);
  if (*channels == 0 || *channels == 3 || (n[0] != 8 && n[0] != 16 && n[0] != 32)) return false;
  return d.f == cudaChannelFormatKindFloat ? n[0] != 8 : d.f == cudaChannelFormatKindSigned || d.f == cudaChannelFormatKindUnsigned;
}

/* ---- the objects --------------------------------------------------------------------------------------- */

struct Level {
  const unsigned char* bytes;
  uint32_t width, height, depth;
  size_t row, slice;
};
struct Texture {
  cudaResourceDesc resource;
  cudaTextureDesc desc;
  Format format;
  unsigned flags = 0;
  bool line = false, volume = false; // an array without a height, an array with a depth that is no layers
  std::vector<Level> levels;
  uint32_t border[4]; // in the bits of the format
};
std::mutex lock;
std::unordered_map<cudaTextureObject_t, std::shared_ptr<const Texture>> objects;
cudaTextureObject_t next_object = 1;

std::shared_ptr<const Texture> find(cudaTextureObject_t object) {
  const std::lock_guard<std::mutex> hold(lock);
  const auto it = objects.find(object);
  return it == objects.end() ? nullptr : it->second;
}

/* ---- from a number to the bits of a texel, for borders --------------------------------------------------- */

uint32_t half_toward_zero(float f) {
  const uint32_t u = bits<uint32_t>(f), sign = u >> 16 & 0x8000u, a = u & 0x7FFFFFFFu;
  if (a > 0x7F800000u) return sign | 0x7E00u;
  if (a == 0x7F800000u) return sign | 0x7C00u;
  if (a >= 0x47800000u) return sign | 0x7BFFu;
  if (a >= 0x38800000u) return sign | ((a - 0x38000000u) >> 13);
  const uint32_t e = a >> 23;
  return e < 102 ? sign : sign | (((a & 0x7FFFFFu) | 0x800000u) >> (126 - e));
}
uint32_t srgb_code(float v) { // the nearest
  const double x = v != v ? 0 : std::min(std::max(double(v), 0.0), 1.0);
  return uint32_t(floor((x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1 / 2.4) - 0.055) * 255 + 0.5));
}
uint32_t border_bits(const Format& f, float v) {
  const uint32_t u = bits<uint32_t>(v), mask = f.bits == 32 ? ~0u : (1u << f.bits) - 1;
  if (f.kind == Class::F16) return half_toward_zero(v);
  if (f.kind == Class::Unorm || f.kind == Class::Snorm) {
    // |v|·(2^n - 1) as |v|·2^n, cut to sixteenths, less |v|; then to the nearest whole number, a tie down
    const double low = f.kind == Class::Unorm ? 0 : -1, one = f.kind == Class::Unorm ? mask + 1.0 : (mask >> 1) + 1.0;
    const double x = v != v ? 0 : std::min(std::max(double(v), low), 1.0), a = fabs(x);
    const int32_t whole = int32_t(ceil(floor(a * one * 16) / 16 - a - 0.5));
    return uint32_t(x < 0 ? -whole : whole) & mask;
  }
  return u & mask;
}

/* ---- where a coordinate lands ---------------------------------------------------------------------------- */

constexpr int32_t kBorder = -1;
struct Axis {
  int32_t at[2];   // the two texels, or kBorder
  uint32_t weight; // of the second, in 1/256
};
int32_t texel_index(int64_t i, int64_t n, cudaTextureAddressMode mode) {
  switch (mode) {
    case cudaAddressModeWrap: return int32_t((i % n + n) % n);
    case cudaAddressModeMirror: {
      const int64_t j = (i % (2 * n) + 2 * n) % (2 * n);
      return int32_t(j < n ? j : 2 * n - 1 - j);
    }
    case cudaAddressModeBorder: return i < 0 || i >= n ? kBorder : int32_t(i);
    default: return int32_t(std::min(std::max<int64_t>(i, 0), n - 1));
  }
}
/* The place of x in 1/256 of a texel, from the left edge of the first one; without a filter only its whole part counts. A normalised
 * coordinate is first cut down to 21 bits after the point, or 22 for a side over 8,192. */
int64_t floor_div(int64_t a, int bits) { return a >> bits; }
Axis place(double x, uint32_t n, cudaTextureAddressMode mode, bool normalized, bool linear) {
  double v = x != x || fabs(x) < 0x1p-126 ? 0 : x;
  if (normalized && (mode == cudaAddressModeWrap || mode == cudaAddressModeMirror)) v = isinf(x) ? 0 : fmod(v, 2.0);
  v = std::min(std::max(v, -0x1p20), 0x1p20);
  int64_t i, k = 0;
  if (normalized) {
    const int fraction = n > 8192 ? 22 : 21;
    v = std::min(std::max(v, -16.0), 16.0);
    const int64_t q = int64_t(floor(ldexp(v, fraction))) * n;
    if (linear) {
      const int64_t t = floor_div(q * 256 - (int64_t(128) << fraction) + (int64_t(1) << (fraction - 1)), fraction);
      i = floor_div(t, 8), k = t & 255;
    } else {
      i = floor_div(q, fraction);
    }
  } else if (linear) {
    const int64_t t = int64_t(floor(v * 256 - 127.5));
    i = floor_div(t, 8), k = t & 255;
  } else {
    i = int64_t(floor(v));
  }
  if (mode == cudaAddressModeClamp && (i < 0 || i >= int64_t(n) - 1)) k = 0; // both are the texel at the edge
  return {{texel_index(i, n, mode), texel_index(i + 1, n, mode)}, uint32_t(k)};
}

/* ---- blending -------------------------------------------------------------------------------------------- */

struct Sample {
  const Level* level;
  int32_t x, y, z; // kBorder in one of them: the border
  uint32_t weight; // in 1/256
  bool there;      // a weight of zero may be a rounded one: a NaN or an infinity shows all the same
};
/* Four texels that are blended together; the sums of two and more groups are added after that. */
struct Group {
  Sample at[4];
};

/* The colors of four channels, or the first of one or two. */
bool srgb(const Texture& t, uint32_t c) { return t.desc.sRGB && (c == 0 || (c < 3 && t.format.channels == 4)) && t.format.bits == 8 && t.format.kind == Class::Unorm; }
uint32_t raw_channel(const Texture& t, const Sample& s, uint32_t c) {
  if (s.x == kBorder || s.y == kBorder || s.z == kBorder) return t.border[c];
  const size_t size = t.format.bits / 8;
  uint32_t v = 0;
  memcpy(&v, s.level->bytes + s.z * s.level->slice + s.y * s.level->row + (s.x * size_t(t.format.channels) + c) * size, size);
  return v;
}
uint32_t half_to_float_bits(uint32_t h) {
  const uint32_t sign = (h & 0x8000u) << 16, e = h >> 10 & 31u, m = h & 1023u;
  if (e == 31) return sign | 0x7F800000u | m << 13;
  if (e) return sign | (e + 112) << 23 | m << 13;
  return sign | bits<uint32_t>(float(m) * 0x1p-24f);
}
/* What a sRGB code gives: the curve with seven bits after the leading one, as the texture unit has it. */
uint32_t linear_from_srgb(uint32_t code);

uint32_t point_value(const Texture& t, uint32_t raw, uint32_t c) {
  const uint32_t n = t.format.bits;
  if (srgb(t, c)) return linear_from_srgb(raw);
  switch (t.format.kind) {
    case Class::F16: return half_to_float_bits(raw);
    case Class::Unorm: return bits<uint32_t>(float(raw / double((1u << n) - 1)));
    case Class::Snorm: {
      const int32_t s = int32_t(raw << (32 - n)) >> (32 - n), top = (1 << (n - 1)) - 1;
      return bits<uint32_t>(float(std::max(s, -top) / double(top)));
    }
    case Class::RawSigned: return uint32_t(int32_t(raw << (32 - n)) >> (32 - n));
    default: return raw;
  }
}

/* v·2^e to `digits` bits, a tie away from zero, no bit below 2^lowest. */
struct Rounded {
  uint64_t m;
  int e;
};
Rounded round_away(uint64_t v, int e, int digits, int lowest) {
  const int width = v ? 64 - __builtin_clzll(v) : 0;
  const int cut = std::max(width - digits, lowest - e);
  if (cut > 0) {
    v = cut > 62 ? 0 : (v + (uint64_t(1) << (cut - 1))) >> cut;
    e += cut;
  }
  return {v, e};
}
/* The blend of floating-point texels. In each group the texels with a weight are cut, toward zero, four bits below the last bit of the
 * one with the largest exponent. The sums are exact, and the result is rounded once: to FP32, or to FP16 for FP16 texels. Where two groups have
 * largest texels of different exponents, a GB10 gives a neighbor of this in 1 of 450 (docs/CUDA_SCOPE.md). */
uint32_t blend_float(const Texture& t, const std::vector<Group>& groups, uint32_t c) {
  const bool half = t.format.kind == Class::F16;
  const int guard = 4;
  bool nan = false, plus = false, minus = false, negative = true;
  int64_t sum[4];
  int exponent[4], used = 0;
  for (const Group& g : groups) {
    int64_t m[4];
    int e[4], top = -10000;
    for (int i = 0; i < 4; i++) {
      m[i] = 0, e[i] = -10000;
      if (!g.at[i].there) continue;
      const uint32_t raw = raw_channel(t, g.at[i], c), exp = half ? raw >> 10 & 31u : raw >> 23 & 255u;
      const uint32_t frac = half ? raw & 1023u : raw & 0x7FFFFFu, sign = half ? raw >> 15 : raw >> 31;
      negative &= sign;
      if (exp == (half ? 31u : 255u)) {
        (frac ? nan : sign ? minus : plus) = true;
        continue;
      }
      if (!g.at[i].weight) continue;
      if (!exp && (!half || !frac)) continue; // FP32 has no subnormals here
      m[i] = half ? (exp ? frac | 1024u : frac) : frac | 0x800000u;
      if (sign) m[i] = -m[i];
      e[i] = half ? (exp ? int(exp) : 1) - 25 : int(exp) - 150;
      top = std::max(top, e[i]);
    }
    if (top == -10000) continue;
    int64_t s = 0;
    for (int i = 0; i < 4; i++) {
      if (!m[i]) continue;
      const int cut = top - guard - e[i];
      const int64_t a = cut <= 0 ? (m[i] < 0 ? -m[i] : m[i]) << -cut : cut > 62 ? 0 : (m[i] < 0 ? -m[i] : m[i]) >> cut;
      s += (m[i] < 0 ? -a : a) * g.at[i].weight;
    }
    sum[used] = s, exponent[used++] = top - guard - 8;
  }
  if (nan || (plus && minus)) return half ? 0x7FFFE000u : 0x7FFFFFFFu;
  if (plus || minus) return plus ? 0x7F800000u : 0xFF800000u;
  int unit = -10000;
  for (int i = 0; i < used; i++) unit = std::max(unit, exponent[i]);
  unit -= 20; // a sum has 38 bits: this is exact, but for a group too small to show
  int64_t total = 0;
  for (int i = 0; i < used; i++) {
    const int up = exponent[i] - unit;
    total += up >= 0 ? sum[i] * (int64_t(1) << up) : sum[i] >> std::min(-up, 63);
  }
  if (total == 0) return negative ? 0x80000000u : 0;
  const uint32_t sign = total < 0 ? 0x80000000u : 0;
  const Rounded r = round_away(uint64_t(total < 0 ? -total : total), unit, half ? 11 : 24, half ? -24 : -149);
  const double v = ldexp(double(r.m), r.e);
  if (half && v >= 65536.0) return sign | 0x7F800000u;
  if (!half && v < 0x1p-126) return sign;
  return sign | bits<uint32_t>(float(v)); // over the largest number: infinity
}
bool whole_number(const Texture& t) { return t.format.kind == Class::Raw || t.format.kind == Class::RawSigned; }
/* Normalised integers are blended as they are. The sum has eight bits more: rounded to 16 bits, a tie up, it is the result. Eight-bit
 * texels are widened to 16 bits, the unsigned ones before the blend and the signed ones after it. */
uint32_t blend_fixed(const Texture& t, const std::vector<Group>& groups, uint32_t c) {
  int64_t sum = 0;
  const uint32_t n = t.format.bits;
  const bool sign = t.format.kind == Class::Snorm || t.format.kind == Class::RawSigned, whole = whole_number(t);
  for (const Group& g : groups)
    for (const Sample& s : g.at) {
      if (!s.weight) continue;
      const uint32_t raw = raw_channel(t, s, c);
      sum += int64_t(s.weight) * (sign ? int64_t(int32_t(raw << (32 - n)) >> (32 - n)) : int64_t(n == 8 && !whole ? raw * 257 : raw));
    }
  if (whole) return uint32_t((sum + (n == 32 ? 0 : 128)) >> 8); // between two mipmap levels
  if (sign && n == 8)
    sum += (sum + (sum >> 12) * 16 + 64) >> 7;
  else
    sum = (sum + 128) >> 8;
  const double top = sign ? 32767 : 65535;
  return bits<uint32_t>(float(std::max(double(sum), -top) / top));
}

uint32_t blend(const Texture& t, const std::vector<Group>& groups, uint32_t c) {
  return t.format.kind == Class::F32 || t.format.kind == Class::F16 ? blend_float(t, groups, c) : blend_fixed(t, groups, c);
}

/* The four weights of a group with the share `whole` of 256, x inside y. The products are rounded so that the parts keep their sum. */
void share(uint32_t whole, uint32_t kx, uint32_t ky, uint32_t out[4]) {
  const uint32_t x1 = (whole * kx + 128) >> 8, x0 = whole - x1;
  const uint32_t y1 = (x1 * ky + 128) >> 8, y0 = (x0 * ky + 127) >> 8;
  out[0] = x0 - y0, out[1] = x1 - y1, out[2] = y0, out[3] = y1;
}
Group plane(const Level& l, const Axis& x, const Axis& y, int32_t z, uint32_t whole) {
  uint32_t w[4];
  share(whole, x.weight, y.weight, w);
  Group g;
  for (int i = 0; i < 4; i++) g.at[i] = {&l, x.at[i & 1], y.at[i >> 1], z, w[i], whole && (!(i & 1) || x.weight) && (!(i >> 1) || y.weight)};
  return g;
}

} // namespace

#include "texture_tables.inc"

/* ---- a read ------------------------------------------------------------------------------------------------ */

namespace {

/* ---- which mipmap level -------------------------------------------------------------------------------------- */

/* The unit works with ten digits. x·2^-u to a whole number, the rest cut or rounded; `unit` is 2^-digits of the leading bit of `of`. */
double unit(double of, int digits) { return of > 0 ? ldexp(1.0, ilogb(of) - digits) : 1.0; }
double cut_to(double x, double u) { return floor(x / u) * u; }
double round_to(double x, double u) { return floor(x / u + 0.5) * u; }
double cut10(double x) { return cut_to(x, unit(x, 9)); }

double sum10(double a, double b) { // |a + b|
  const double large = std::max(fabs(a), fabs(b)), small = std::min(fabs(a), fabs(b)), u = unit(large, 9);
  return cut10((a < 0) == (b < 0) ? large + cut_to(small, u) : large - round_to(small, u));
}
/* A derivative in texels of a side: ten digits times ten digits. The multiplier leaves out what is below an eighth of the last place of
 * a derivative, row by row, and adds seven eighths before it cuts the product to ten digits. */
double scaled10(float d, uint32_t side) {
  const double a = d != d || fabsf(d) < 0x1p-126f ? 0 : std::min(fabs(double(d)), 0x1p100);
  if (a == 0) return 0;
  const int ea = ilogb(a) - 9, en = ilogb(double(side)) - 9;
  const uint32_t m = uint32_t(ldexp(a, -ea)), n = uint32_t(ldexp(double(side), -en));
  uint32_t eighths = 7;
  for (int i = 0; i < 10; i++)
    if (n >> i & 1u) eighths += m << i >> 6;
  const double p = cut10(ldexp(eighths, ea + en + 9 - 3));
  return d < 0 ? -p : p;
}
/* A length: the larger side and 11/32 of the smaller one. */
double length10(double a, double b) {
  const double large = std::max(a, b), small = std::min(a, b);
  return large + round_to(small * 11 / 32, unit(small, 11));
}
/* The level for two derivatives in texels, in 1/256: the longest of both and of 11/16 of their sum and of their difference. */
constexpr int32_t kNoLevel = -(1 << 24);
int32_t level_of(const double a[2], const double b[2]) {
  double longest = std::max(length10(fabs(a[0]), fabs(a[1])), length10(fabs(b[0]), fabs(b[1])));
  for (const int s : {1, -1}) {
    const double u = sum10(a[0], s * b[0]), v = sum10(a[1], s * b[1]), large = std::max(u, v), small = std::min(u, v);
    longest = std::max(longest, cut10(round_to(large * 11 / 16, unit(large, 10))) + round_to(small * 121 / 512, unit(small, 12)));
  }
  if (!(longest > 0)) return kNoLevel;
  const int e = ilogb(longest);
  return e * 256 + kLog2[int(ldexp(longest, 8 - e)) - 256];
}
int32_t in_256ths(float level) { // cut toward zero; NaN is 0
  if (level != level) return 0;
  return int32_t(std::min(std::max(level, -65536.0f), 65536.0f) * 256.0f);
}

/* ---- the texels of a read ------------------------------------------------------------------------------------ */

/* Coordinates that are not normalised do not wrap. */
cudaTextureAddressMode mode_of(const Texture& t, int d) {
  const cudaTextureAddressMode m = t.desc.addressMode[d];
  return t.desc.normalizedCoords || m == cudaAddressModeBorder ? m : cudaAddressModeClamp;
}
/* More than one level takes normalised coordinates only, whatever the description says. */
bool normalized(const Texture& t) { return t.desc.normalizedCoords || t.levels.size() > 1; }
int32_t layer_of(int32_t layer, uint32_t layers) { return int32_t(std::min(uint32_t(layer), layers - 1)); }

/* The texels that a read takes from one level, with the share `whole` of 256 between them. */
void groups_of(const Texture& t, uint32_t level, const TextureRead& r, uint32_t whole, bool linear, std::vector<Group>* out) {
  const Level& l = t.levels[level];
  const bool norm = normalized(t);
  const auto axis = [&](int d, uint32_t n, float v) { return place(v, n, mode_of(t, d), norm, linear); };
  const auto flat = [&](float y, int32_t z) {
    out->push_back(plane(l, axis(0, l.width, r.at[0]), axis(1, l.height, y), z, whole));
  };
  switch (r.shape) {
    case Shape::D1: return flat(0, 0);
    case Shape::D2: return flat(r.at[1], 0);
    case Shape::Layered1: // without a second side; D1 is a read of D2 at y = 0, which a border can reach
      out->push_back(plane(l, axis(0, l.width, r.at[0]), {{0, 0}, 0}, layer_of(r.layer, l.depth), whole));
      return;
    case Shape::Layered2: return flat(r.at[1], layer_of(r.layer, l.depth));
    case Shape::D3: {
      const Axis x = axis(0, l.width, r.at[0]), y = axis(1, l.height, r.at[1]), z = axis(2, l.depth, r.at[2]);
      const uint32_t far = (whole * z.weight + 127) >> 8;
      out->push_back(plane(l, x, y, z.at[0], whole - far));
      out->push_back(plane(l, x, y, z.at[1], far));
      return;
    }
    default: stop("this kind of texture read is not there");
  }
}
} // namespace

Texel read_texture(cudaTextureObject_t object, const TextureRead& r) {
  const std::shared_ptr<const Texture> found = find(object);
  if (!found) stop("a read of a texture object that does not live");
  const Texture& t = *found;
  Texel out = {{0, 0, 0, 0}, true};
  const uint32_t channels = t.format.channels;
  const bool memory = t.resource.resType == cudaResourceTypeLinear;
  if (memory != (r.shape == Shape::Fetch)) return out;
  if (memory) {
    const Level& l = t.levels[0];
    if (uint32_t(r.layer) >= l.width) return out;
    for (uint32_t c = 0; c < channels; c++) out.word[c] = point_value(t, raw_channel(t, {&l, r.layer, 0, 0, 256, true}, c), c);
    return out;
  }
  const bool linear = t.desc.filterMode == cudaFilterModeLinear;
  if (t.flags & cudaArrayCubemap) stop("a read of a cubemap is not there");
  const bool layered = t.flags & cudaArrayLayered, one_line = t.line;
  const bool fits = r.shape == Shape::D3 ? t.volume : r.shape == Shape::Layered1 ? layered && one_line : r.shape == Shape::Layered2 ? layered && !one_line : !layered && !t.volume;
  if (!fits) stop("a texture read with another number of dimensions than its array");
  if (srgb(t, 0) && (linear || (t.levels.size() > 1 && t.desc.mipmapFilterMode == cudaFilterModeLinear))) stop("a linear filter over sRGB texels is not there");
  if (r.shape == Shape::Gather) {
    if (t.levels.size() > 1 || one_line) stop("tex2Dgather of anything but a 2D array is not there");
    const Level& l = t.levels[0];
    const Axis x = place(r.at[0], l.width, mode_of(t, 0), normalized(t), true);
    const Axis y = place(r.at[1], l.height, mode_of(t, 1), normalized(t), true);
    const int order[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    const uint32_t c = uint32_t(r.layer);
    for (int i = 0; i < 4 && c < channels; i++) {
      const Sample one = {&l, x.at[order[i][0]], y.at[order[i][1]], 0, 256, true};
      out.word[i] = whole_number(t) || srgb(t, c) ? point_value(t, raw_channel(t, one, c), c) : blend(t, {{{one, {}, {}, {}}}}, c); // as a filter gives it
    }
    return out;
  }
  uint32_t level = 0, next = 0; // and the share of the next one
  bool filter = linear;         // one of the filters is on: the texel goes through the blend, also alone
  if (t.resource.resType == cudaResourceTypeMipmappedArray) {
    int32_t at = 0;
    if (r.detail == Detail::Level) at = in_256ths(r.level);
    if (r.detail == Detail::Gradient) {
      if (t.desc.maxAnisotropy > 1) stop("a gradient read with maxAnisotropy over 1 is not there");
      const Level& l = t.levels[0];
      const double dx[2] = {scaled10(r.dx[0], l.width), scaled10(r.dx[1], l.height)}, dy[2] = {scaled10(r.dy[0], l.width), scaled10(r.dy[1], l.height)};
      at = level_of(dx, dy);
    }
    if (r.detail != Detail::Base) at += in_256ths(t.desc.mipmapLevelBias);
    at = std::max(std::min(at, in_256ths(t.desc.maxMipmapLevelClamp)), in_256ths(t.desc.minMipmapLevelClamp));
    at = std::min(std::max(at, 0), int32_t(t.levels.size() - 1) * 256);
    if (t.desc.mipmapFilterMode == cudaFilterModeLinear) level = uint32_t(at) >> 8, next = uint32_t(at) & 255u, filter = next || !whole_number(t);
    else level = uint32_t(at + 128) >> 8;
  }
  std::vector<Group> groups; // two for a volume, and as many again for a second level
  groups_of(t, level, r, 256 - next, linear, &groups);
  if (next) groups_of(t, level + 1, r, next, linear, &groups);
  for (uint32_t c = 0; c < channels; c++) {
    if (!filter) out.word[c] = point_value(t, raw_channel(t, groups[0].at[0], c), c);
    else out.word[c] = blend(t, groups, c);
  }
  return out;
}

} // namespace emu

/* ---- the calls ---------------------------------------------------------------------------------------------- */

using namespace emu;

namespace {
cudaError_t make_array(std::unique_ptr<cudaArray>* out, const cudaChannelFormatDesc* desc, cudaExtent e, unsigned flags) {
  auto a = std::make_unique<cudaArray>();
  if (!desc || !format_of(*desc, &a->channels, &a->bits)) return cudaErrorInvalidChannelDescriptor;
  const bool layered = flags & cudaArrayLayered, cube = flags & cudaArrayCubemap;
  if (flags & ~unsigned(cudaArrayLayered | cudaArrayCubemap | cudaArraySurfaceLoadStore | cudaArrayTextureGather)) return cudaErrorInvalidValue;
  if (!e.width || (layered && !e.depth) || (!layered && !cube && e.depth && !e.height)) return cudaErrorInvalidValue;
  if (cube && (e.width != e.height || (layered ? e.depth % 6 || !e.depth : e.depth != 6))) return cudaErrorInvalidValue;
  if ((flags & cudaArrayTextureGather) && (!e.height || e.depth)) return cudaErrorInvalidValue;
  a->desc = *desc, a->extent = e, a->flags = flags;
  a->bytes.resize(a->texel() * a->width() * a->height() * a->depth());
  *out = std::move(a);
  return cudaSuccess;
}
} // namespace

extern "C" {

cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f) { return {x, y, z, w, f}; }

cudaError_t cudaMalloc3DArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, cudaExtent extent, unsigned int flags) {
  if (!array) return cudaErrorInvalidValue;
  std::unique_ptr<cudaArray> a;
  const cudaError_t e = make_array(&a, desc, extent, flags);
  if (!e) *array = a.release();
  return e;
}
cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, size_t width, size_t height, unsigned int flags) {
  return cudaMalloc3DArray(array, desc, {width, height, 0}, flags);
}
cudaError_t cudaFreeArray(cudaArray_t array) {
  if (array && array->of_mipmap) return cudaErrorInvalidValue;
  delete array;
  return cudaSuccess;
}
cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t* out, const cudaChannelFormatDesc* desc, cudaExtent e, unsigned int levels,
                                     unsigned int flags) {
  if (!out) return cudaErrorInvalidValue;
  const bool stack = flags & (cudaArrayLayered | cudaArrayCubemap);
  unsigned most = 1;
  for (size_t side = std::max({e.width, e.height, stack ? size_t(0) : e.depth}); side > 1; side >>= 1) most++;
  auto m = std::make_unique<cudaMipmappedArray>();
  const auto half = [](size_t n, unsigned l) { return n ? std::max<size_t>(n >> l, 1) : 0; };
  for (unsigned l = 0; l < std::min(std::max(levels, 1u), most); l++) {
    std::unique_ptr<cudaArray> a;
    if (const cudaError_t r = make_array(&a, desc, {half(e.width, l), half(e.height, l), stack ? e.depth : half(e.depth, l)}, flags)) return r;
    a->of_mipmap = true;
    m->levels.push_back(std::move(a));
  }
  *out = m.release();
  return cudaSuccess;
}
cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t* out, cudaMipmappedArray_const_t m, unsigned int level) {
  if (!out || !m || level >= m->levels.size()) return cudaErrorInvalidValue;
  *out = m->levels[level].get();
  return cudaSuccess;
}
cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t m) {
  delete m;
  return cudaSuccess;
}
cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc* desc, cudaExtent* extent, unsigned int* flags, cudaArray_t a) {
  if (!a) return cudaErrorInvalidValue;
  if (desc) *desc = a->desc;
  if (extent) *extent = a->extent;
  if (flags) *flags = a->flags;
  return cudaSuccess;
}

/* One side of a copy: an array, whose units are texels, or memory with a pitch. */
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p) {
  if (!p || !p->srcArray == !p->srcPtr.ptr || !p->dstArray == !p->dstPtr.ptr) return cudaErrorInvalidValue;
  if (p->srcArray && p->dstArray && p->srcArray->texel() != p->dstArray->texel()) return cudaErrorInvalidValue;
  const size_t unit = p->srcArray ? p->srcArray->texel() : p->dstArray ? p->dstArray->texel() : 1, row = p->extent.width * unit;
  struct Side {
    unsigned char* at;
    size_t pitch, slice;
  };
  const auto side = [&](cudaArray_t a, const cudaPitchedPtr& m, const cudaPos& o, Side* s) {
    if (a) {
      if (o.x > a->width() || p->extent.width > a->width() - o.x || o.y > a->height() || p->extent.height > a->height() - o.y ||
          o.z > a->depth() || p->extent.depth > a->depth() - o.z)
        return false;
      s->pitch = a->width() * a->texel(), s->slice = s->pitch * a->height();
      s->at = a->bytes.data() + o.z * s->slice + o.y * s->pitch + o.x * a->texel();
      return true;
    }
    s->pitch = m.pitch, s->slice = m.pitch * m.ysize;
    s->at = static_cast<unsigned char*>(m.ptr) + o.z * s->slice + o.y * s->pitch + o.x; // bytes, also for a copy with an array
    return o.x + row <= m.pitch || (p->extent.height <= 1 && p->extent.depth <= 1);
  };
  Side from, to;
  if (!side(p->srcArray, p->srcPtr, p->srcPos, &from) || !side(p->dstArray, p->dstPtr, p->dstPos, &to)) return cudaErrorInvalidValue;
  for (size_t z = 0; z < p->extent.depth; z++)
    for (size_t y = 0; y < p->extent.height; y++) memmove(to.at + z * to.slice + y * to.pitch, from.at + z * from.slice + y * from.pitch, row);
  return cudaSuccess;
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* object, const cudaResourceDesc* resource, const cudaTextureDesc* d,
                                    const cudaResourceViewDesc* view) {
  if (view) stop("cudaCreateTextureObject: resource views are not there");
  if (!object || !resource || !d || resource->flags) return cudaErrorInvalidValue;
  auto t = std::make_shared<Texture>();
  t->resource = *resource, t->desc = *d;
  for (const auto mode : d->addressMode)
    if (unsigned(mode) > cudaAddressModeBorder) return cudaErrorInvalidValue;
  if (unsigned(d->filterMode) > cudaFilterModeLinear || unsigned(d->mipmapFilterMode) > cudaFilterModeLinear || unsigned(d->readMode) > cudaReadModeNormalizedFloat)
    return cudaErrorInvalidValue;
  cudaChannelFormatDesc f;
  const auto add = [&](const cudaArray& a) {
    const size_t row = a.texel() * a.width();
    t->levels.push_back({a.bytes.data(), a.width(), a.height(), a.depth(), row, row * a.height()});
  };
  const auto whole = [&](const cudaArray& a) {
    f = a.desc, t->flags = a.flags, t->line = !a.extent.height;
    t->volume = a.extent.depth && !(a.flags & (cudaArrayLayered | cudaArrayCubemap));
  };
  switch (resource->resType) {
    case cudaResourceTypeArray:
      if (!resource->res.array.array) return cudaErrorInvalidValue;
      whole(*resource->res.array.array);
      add(*resource->res.array.array);
      break;
    case cudaResourceTypeMipmappedArray:
      if (!resource->res.mipmap.mipmap) return cudaErrorInvalidValue;
      whole(*resource->res.mipmap.mipmap->levels[0]);
      for (const auto& a : resource->res.mipmap.mipmap->levels) add(*a);
      break;
    case cudaResourceTypeLinear: f = resource->res.linear.desc; break;
    case cudaResourceTypePitch2D: f = resource->res.pitch2D.desc; break;
    default: return cudaErrorInvalidValue;
  }
  Format& m = t->format;
  if (!format_of(f, &m.channels, &m.bits)) return cudaErrorInvalidChannelDescriptor;
  const size_t texel = m.channels * (m.bits / 8);
  if (resource->resType == cudaResourceTypeLinear) {
    const auto& l = resource->res.linear;
    if (!l.devPtr) return cudaErrorInvalidValue;
    t->levels.push_back({static_cast<const unsigned char*>(l.devPtr), uint32_t(l.sizeInBytes / texel), 1, 1, l.sizeInBytes, l.sizeInBytes});
  } else if (resource->resType == cudaResourceTypePitch2D) {
    const auto& l = resource->res.pitch2D;
    if (!l.devPtr || !l.width || !l.height || l.pitchInBytes < l.width * texel || l.pitchInBytes % 32) return cudaErrorInvalidValue;
    t->levels.push_back({static_cast<const unsigned char*>(l.devPtr), uint32_t(l.width), uint32_t(l.height), 1, l.pitchInBytes, l.pitchInBytes * l.height});
  }
  const bool number = f.f == cudaChannelFormatKindFloat;
  if (d->readMode == cudaReadModeNormalizedFloat && (number || m.bits == 32)) return cudaErrorInvalidNormSetting;
  if (d->filterMode == cudaFilterModeLinear && !number && d->readMode == cudaReadModeElementType) return cudaErrorInvalidFilterSetting;
  const bool sign = f.f == cudaChannelFormatKindSigned;
  m.kind = number ? (m.bits == 16 ? Class::F16 : Class::F32) : d->readMode == cudaReadModeNormalizedFloat ? (sign ? Class::Snorm : Class::Unorm) : sign ? Class::RawSigned : Class::Raw;
  for (const Level& l : t->levels)
    if (resource->resType != cudaResourceTypeLinear && std::max({l.width, l.height, l.depth}) > 16384) stop("a texture with a side over 16,384 is not there");
  for (int c = 0; c < 4; c++) t->border[c] = srgb(*t, uint32_t(c)) ? srgb_code(d->borderColor[c]) : border_bits(m, d->borderColor[c]);
  const std::lock_guard<std::mutex> hold(lock);
  *object = next_object++;
  objects.emplace(*object, std::move(t));
  return cudaSuccess;
}
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t object) {
  const std::lock_guard<std::mutex> hold(lock);
  return objects.erase(object) || !object ? cudaSuccess : cudaErrorInvalidValue;
}
cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc* resource, cudaTextureObject_t object) {
  const auto t = find(object);
  if (!t || !resource) return cudaErrorInvalidValue;
  *resource = t->resource;
  return cudaSuccess;
}
cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc* texture, cudaTextureObject_t object) {
  const auto t = find(object);
  if (!t || !texture) return cudaErrorInvalidValue;
  *texture = t->desc;
  return cudaSuccess;
}
}
