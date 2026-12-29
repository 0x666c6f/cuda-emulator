#ifndef CUDA_EMU_MMA_EXACT_H
#define CUDA_EMU_MMA_EXACT_H

#include "cuda_emu.h"

// Opt-in mathematical reference for finite m16n8k16.row.col, FP32 C/D.
// One final RN-even rounding. PTX does not specify that accumulation policy.
namespace emu::mma_exact {
namespace detail {

struct Value {
  uint32_t mantissa;
  int exponent;
  bool negative;
};

template <int E, int M>
inline Value decode(uint32_t bits) {
  constexpr unsigned mask = (1u << E) - 1;
  const unsigned e = (bits >> M) & mask;
  if (e == mask) stop("nonfinite operand in exact mma");
  return {(bits & ((1u << M) - 1)) | (e ? 1u << M : 0u),
          int(e ? e : 1) - int(mask / 2) - M, bool((bits >> (E + M)) & 1)};
}

// Smallest BF16 product is 2^-266. Sixteen products and C have magnitude
// below 2^261. Accumulate positive and negative terms separately in units
// of 2^-266. Each unshifted product or addend fits in 24 bits.
struct Sum {
  static constexpr int words = 17;
  uint32_t side[2][words] = {};

  void add(Value v) {
    const unsigned shift = v.exponent + 266;
    uint64_t carry = uint64_t(v.mantissa) << (shift % 32);
    for (unsigned i = shift / 32; carry; ++i) {
      carry += side[v.negative][i];
      side[v.negative][i] = uint32_t(carry);
      carry >>= 32;
    }
  }

  uint32_t finish() {
    int i = words - 1;
    while (i >= 0 && side[0][i] == side[1][i]) --i;
    if (i < 0) return 0;  // exact zero, including all zero inputs
    const bool neg = side[0][i] < side[1][i];
    const uint32_t sign = neg ? 0x80000000u : 0;
    uint32_t* mag = side[neg];
    uint64_t borrow = 0;
    for (int j = 0; j < words; ++j) {
      const uint64_t diff = uint64_t(mag[j]) - side[!neg][j] - borrow;
      mag[j] = uint32_t(diff);
      borrow = diff >> 63;
    }
    auto bit = [&](int p) { return (mag[p / 32] >> (p % 32)) & 1u; };
    int top = words * 32 - 1;
    while (!bit(top)) --top;
    if (top > 266 + 127) return sign | 0x7f800000u;
    // The subnormal spacing is 2^-149. Adding the retained significand
    // to the exponent field handles carries to normal values and infinity.
    const int low = top < 266 - 126 ? 266 - 149 : top - 23;
    uint32_t kept = 0;
    for (int j = top; j >= low; --j) kept = (kept << 1) | bit(j);
    if (bit(low - 1)) {
      bool up = kept & 1u;
      for (int j = low - 2; j >= 0 && !up; --j) up = bit(j);
      if (up) ++kept;
    }
    return sign | ((uint32_t(low - (266 - 149)) << 23) + kept);
  }
};

enum class Op { half_acc, bf_zero, bf_acc };

template <Op op>
void warp(Lane* const lanes[32]) {
  // PTX ISA 9.5 section 9.7.16.5.8. A registers alternate row halves,
  // then K halves. B registers select K halves. Each pair is low first.
  Value a[16][16], b[8][16];
  auto unpack = [](uint16_t h) {
    return op == Op::half_acc ? decode<5, 10>(h) : decode<8, 7>(h);
  };
  for (int t = 0; t < 32; ++t) {
    const uint32_t* in = lanes[t]->in;
    for (int j = 0; j < 4; ++j) {
      const int k = 2 * (t % 4) + (j & 1) + 8 * (j / 2);
      const int shift = 16 * (j & 1);
      a[t / 4][k] = unpack(uint16_t(in[4 + 2 * (j / 2)] >> shift));
      a[t / 4 + 8][k] = unpack(uint16_t(in[5 + 2 * (j / 2)] >> shift));
      b[t / 4][k] = unpack(uint16_t(in[8 + j / 2] >> shift));
    }
  }
  for (int t = 0; t < 32; ++t) {
    for (int j = 0; j < 4; ++j) {
      Sum sum;
      if constexpr (op != Op::bf_zero) sum.add(decode<8, 23>(lanes[t]->in[j]));
      for (int k = 0; k < 16; ++k) {
        const Value x = a[t / 4 + 8 * (j / 2)][k], y = b[2 * (t % 4) + j % 2][k];
        sum.add({x.mantissa * y.mantissa, x.exponent + y.exponent, x.negative != y.negative});
      }
      lanes[t]->out[j] = sum.finish();
    }
  }
}

// In the library, for the reason at the exchanges of cuda_emu.h.
extern template void warp<Op::half_acc>(Lane* const lanes[32]);
extern template void warp<Op::bf_zero>(Lane* const lanes[32]);
extern template void warp<Op::bf_acc>(Lane* const lanes[32]);

template <Op op>
inline void issue(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  running_lane();
  uint32_t in[10] = {};
  if constexpr (op != Op::bf_zero) memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  in[8] = b0;
  in[9] = b1;
  memcpy(c, warp_op(warp<op>, in, 10).out, 16);
}
}  // namespace detail

inline void fp16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  if (!B.cur || B.cur->state != RUN) stop("exact mma outside a running lane");
  detail::issue<detail::Op::half_acc>(c, a, b[0], b[1]);
}

inline void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  if (!B.cur || B.cur->state != RUN) stop("exact mma outside a running lane");
  detail::issue<detail::Op::bf_zero>(c, a, b0, b1);
}

inline void mma_bf16_acc(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  if (!B.cur || B.cur->state != RUN) stop("exact mma outside a running lane");
  detail::issue<detail::Op::bf_acc>(c, a, b0, b1);
}

}  // namespace emu::mma_exact
#endif
