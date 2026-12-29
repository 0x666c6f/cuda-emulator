// SPDX-License-Identifier: Apache-2.0
// Measured GB10 .approx.ftz.f32 results. See tests/approx_ftz for the capture.
#ifndef CUDA_EMU_GB10_APPROX_FTZ_H
#define CUDA_EMU_GB10_APPROX_FTZ_H

#include <stddef.h>
#include <stdint.h>
#include <vector>

namespace emu {

class Gb10ApproxFtz {
  static constexpr uint32_t n = 1u << 23;
  static constexpr uint32_t sign = 0x80000000u;
  static constexpr uint32_t inf = 0x7f800000u;
  static constexpr uint32_t nan = 0x7fffffffu;

  // Each bit plane records one bit of the change to the next word.
  struct Block { uint32_t base, low, high; };
  std::vector<Block> blocks;

  uint32_t sample(unsigned table, uint32_t index) const {
    const Block& b = blocks[(table * n + index) / 32];
    const uint32_t mask = (1u << (index % 32)) - 1;
    const unsigned delta = __builtin_popcount(b.low & mask) + 2 * __builtin_popcount(b.high & mask);
    return table == 0 ? b.base + delta : b.base - delta;
  }

  uint32_t exponential(uint32_t x) const {
    const uint32_t mag = x & ~sign;
    const unsigned bin = mag >> 23;
    if (bin < 104) return 0x3f800000u;
    if (x & sign) {
      if (mag > 0x42fc0000u) return 0;  // below -126
    } else if (mag >= 0x43000000u) return inf;  // at least 128

    // Truncate the magnitude to 23 fractional bits. Negative nonintegers
    // use the one's complement of this fraction, not its arithmetic inverse.
    const uint32_t m = n | (mag & (n - 1));
    const uint32_t fixed = bin < 127 ? m >> (127 - bin) : m << (bin - 127);
    const uint32_t whole = fixed >> 23, frac = fixed & (n - 1);
    if (!(x & sign)) return sample(0, frac) - n + whole * n;
    if (!frac) return (127 - whole) * n;
    return sample(0, n - 1 - frac) - (whole + 2) * n;
  }

 public:
  static constexpr size_t bytes = n;  // four tables of 2^23 two-bit steps

  // Input is the decompressed gb10.xz. Own the decoded blocks. The checksum
  // identifies this exact recording and also rejects damaged payloads.
  bool load(const unsigned char* data, size_t size) {
    blocks.clear();
    if (!data || size != bytes) return false;
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) hash = (hash ^ data[i]) * 1099511628211ull;
    if (hash != 0xd64e7535db2c514cull) return false;
    constexpr uint32_t first[] = {0x40000000u, 0x3f800000u, 0x3f800000u, 0x3f3504f2u};
    blocks.reserve(4 * n / 32);
    for (unsigned table = 0; table < 4; ++table) {
      uint32_t word = first[table];
      for (uint32_t i = 0; i < n; ++i) {
        const unsigned step = (data[(table * n + i) / 4] >> (2 * (i % 4))) & 3;
        word = table == 0 ? word + step : word - step;
        if (i % 32 == 0) {
          blocks.push_back({word, 0, 0});
        } else {
          const unsigned bit = i % 32 - 1;
          blocks.back().low |= (step & 1) << bit;
          blocks.back().high |= (step >> 1) << bit;
        }
      }
    }
    return true;
  }

  // Operation numbers match ApproxFtzCapture. On failure leave out intact.
  bool lookup(uint32_t input, unsigned op, uint32_t& out) const {
    if (blocks.size() != 4 * n / 32 || op > 2) return false;
    const uint32_t mag = input & ~sign, s = input & sign;
    const uint32_t bin = mag >> 23, frac = mag & (n - 1);
    if (mag > inf) out = nan;
    else if (op == 0) out = exponential(input);
    else if (!bin) out = s | inf;
    else if (op == 1) {
      // Only the exact power 2^126 in bin 253 retains a normal reciprocal.
      if (bin >= 253) out = s | (mag == 0x7e800000u ? n : 0u);
      else out = s | (sample(1, frac) + (127u - bin) * n);
    } else if (s) out = nan;
    else if (mag == inf) out = 0;
    else {
      const unsigned half = (bin + 1) / 2;
      out = sample(2 + ((bin + 1) & 1), frac) + (64u - half) * n;
    }
    return true;
  }
};

}  // namespace emu
#endif
