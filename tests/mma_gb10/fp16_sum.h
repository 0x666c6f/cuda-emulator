// One element of an FP16 tensor instruction as a GB10 forms it (README.md), for the references of the W25 fixtures. Integers, and no code of emu/.
//
// SPDX-License-Identifier: Apache-2.0
#ifndef MMA_GB10_FP16_SUM_H
#define MMA_GB10_FP16_SUM_H

#include <stdint.h>

// `c`, an FP32, and the results in units of 2^-36. Weights in units of 2^-12, none below 2^-14 but zero; activations in units of 2^-24.
class Fp16Sum {
  int64_t term_[17];
  int count_ = 0, top_ = -1;
  static int64_t magnitude(int64_t v) { return v < 0 ? -v : v; }
  static int highest(int64_t v) { return 63 - __builtin_clzll((uint64_t)magnitude(v)); }
  static int64_t cut(int64_t v, int low) { return low <= 0 ? v : v < 0 ? -(-v >> low << low) : v >> low << low; }
  void put(int64_t v, int exponent) {
    term_[count_++] = v;
    if (v && exponent > top_) top_ = exponent;
  }

 public:
  explicit Fp16Sum(int64_t c) { put(c, c ? highest(c) : 0); }
  void product(int64_t weight, int64_t x) {
    const int least = 10;  // the exponent of 2^-14: an FP16 below it has the same field
    const int of_x = x ? highest(x) : 0;
    put(weight * x, weight && x ? highest(weight) + (of_x < least ? least : of_x) : 0);
  }
  int64_t result() const {
    int64_t sum = 0;
    for (int i = 0; i < count_; i++) sum += cut(term_[i], top_ - 25);
    return sum ? cut(sum, highest(sum) - 23) : 0;
  }
};

#endif
