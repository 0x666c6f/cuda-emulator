// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5, default compilation. See tests/cycles for measured inputs.
#ifndef CUDA_EMU_GB10_MATH_H
#define CUDA_EMU_GB10_MATH_H

#include "gb10_approx_ftz.h"
#include "rounding.h"

namespace emu {
class Gb10Math {
  static constexpr uint32_t quarter = 1u << 23;
  static constexpr uint32_t sign = 1u << 31;
  std::vector<uint32_t> sine;
  Gb10ApproxFtz table;

 public:
  static constexpr size_t bytes = 8556835;

  // Per host thread, shared by that thread's simulated lanes. The caller
  // may release both buffers on return. A failed load removes prior data.
  static Gb10Math& local() {
    static thread_local Gb10Math state;
    return state;
  }

  bool load(const unsigned char* data, size_t size, const unsigned char* steps, size_t count) {
    sine.clear();
    if (!data || size != bytes) return false;
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) hash = (hash ^ data[i]) * 1099511628211ull;
    if (hash != 0x259c14131a087badull || !table.load(steps, count)) return false;
    std::vector<uint32_t> words(quarter);
    size_t i = 0;
    uint32_t value = 0;
    for (auto& word : words) {
      uint32_t z = 0;
      for (unsigned shift = 0;; shift += 7) {
        if (i == size || shift > 28) return false;
        const uint32_t byte = data[i++];
        if (shift == 28 && byte > 15) return false;
        z |= (byte & 127) << shift;
        if (!(byte & 128)) break;
      }
      value += (z >> 1) ^ (0u - (z & 1));
      word = value;
    }
    if (i != size) return false;
    sine.swap(words);
    return true;
  }

  float trig(float x, bool cosine) const {
    if (sine.size() != quarter) stop("GB10 math tables not loaded");
    const uint32_t w = bits<uint32_t>(x);
    const unsigned bin = (w >> 23) & 255;
    if (bin == 255) return bits<float>(0x7fffffffu);
    // Truncate |x| to 25 fractional bits. Only the fractional part matters.
    const uint32_t m = quarter | (w & (quarter - 1));
    uint32_t phase = bin < 102 || bin >= 150 ? 0 : bin < 125 ? m >> (125 - bin) : m << (bin - 125);
    if (cosine) phase += quarter;
    const uint32_t index = ((phase & quarter) ? ~phase : phase) & (quarter - 1);
    const uint32_t flip = (phase & (2 * quarter)) ? sign : 0;
    return bits<float>(sine[index] ^ flip ^ (cosine ? 0 : w & sign));
  }

  float fast_div(float x, float y) const {
    using namespace rounding;
    if (sine.size() != quarter) stop("GB10 math tables not loaded");
    if ((bits<uint32_t>(y) & ~sign) < 0x00800000u) {
      x = mul<F32, rn>(x, 0x1p24f);
      y = mul<F32, rn>(y, 0x1p24f);
    }
    uint32_t r;
    if (!table.lookup(bits<uint32_t>(y), 1, r)) stop("missing GB10 reciprocal");
    return mul<F32, rn>(x, bits<float>(r));
  }
};
}  // namespace emu

static inline float __sin2pif(float x) noexcept { return emu::Gb10Math::local().trig(x, false); }
static inline float __cos2pif(float x) noexcept { return emu::Gb10Math::local().trig(x, true); }
static inline void __sincos2pif(float x, float* s, float* c) noexcept {
  if (!s || !c) emu::stop("null __sincos2pif output");
  *s = __sin2pif(x);
  *c = __cos2pif(x);
}
static inline float __fdividef(float x, float y) { return emu::Gb10Math::local().fast_div(x, y); }
static inline float fdividef(float x, float y) {
  return emu::rounding::div<emu::rounding::F32, emu::rounding::rn>(x, y);
}
static inline double fdivide(double x, double y) {
  return emu::rounding::div<emu::rounding::F64, emu::rounding::rn>(x, y);
}

#endif
