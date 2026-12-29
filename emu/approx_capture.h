// SPDX-License-Identifier: Apache-2.0
// Read-only replay of one complete capture from tests/approx_ftz/capture.cu.
// The caller owns the bytes and must keep them alive and immutable.
#ifndef CUDA_EMU_APPROX_CAPTURE_H
#define CUDA_EMU_APPROX_CAPTURE_H

#include <stdint.h>
#include <stddef.h>

namespace emu {
namespace approx_detail {
// Shorter columns are used only by the synthetic format test.
template <unsigned FractionBits>
class Capture {
  static_assert(FractionBits <= 23);
  static constexpr uint32_t count = 1u << FractionBits;
  struct Column {
    const unsigned char* raw;
    uint32_t offset;
  };
  Column columns[512][3]{};
  bool valid = false;

  static uint32_t read(const unsigned char* p) {
    return p[0] | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  }

 public:
  // Wire order is EX2, RCP, RSQ. Reject a partial capture, even if a
  // requested word happens to precede the damage. Never fall back to math.
  bool load(const unsigned char* p, size_t bytes) {
    valid = false;
    if (!p) return false;
    for (unsigned j = 0; j < 512; ++j) {
      const unsigned bin = j < 2 ? 127 + j : j < 129 ? j - 2 : j;
      for (unsigned op = 0; op < 3; ++op) {
        if (bytes < 16 || read(p) != bin || read(p+4) != op) return false;
        const uint32_t kind = read(p+8), v = read(p+12);
        p += 16;
        bytes -= 16;
        if (kind > 2 || (j < 2 && kind != 2)) return false;
        Column& col = columns[bin][op];
        if (kind == 2) {
          if (bytes < count*4 || read(p) != v) return false;
          col = {p, 0};
          p += count*4;
          bytes -= count*4;
        } else if (kind == 1) {
          col = {columns[(bin & 1) ? 127 : 128][op].raw, v};
        } else {
          col = {nullptr, v};
        }
      }
    }
    valid = bytes == 0;
    return valid;
  }

  bool lookup(uint32_t input, unsigned op, uint32_t& result) const {
    const uint32_t f = input & 0x7fffffu;
    if (!valid || op >= 3 || f >= count) return false;
    const Column& col = columns[input >> 23][op];
    result = col.offset + (col.raw ? read(col.raw + f*4) : 0u);
    return true;
  }
};
}  // namespace approx_detail

using ApproxFtzCapture = approx_detail::Capture<23>;
}  // namespace emu
#endif
