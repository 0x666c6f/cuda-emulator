// SPDX-License-Identifier: Apache-2.0 AND MIT
// W25's codebook and packing are from spark.cu, Copyright (c) 2026 Andre Ginja, MIT License.
//
// One route of a W25 expert in scalar code, from the record's definition (Sparkplug docs/WEIGHT_FORMAT.md 6.5). The order
// of the sums is read off k07_ring.cu. Shares no code with the kernels or the emulator. Tensor products are integers.
#include "reference.h"

#include "../mma_gb10/fp16_sum.h"

#include <math.h>
#include <string.h>

namespace {
constexpr int64_t kCode[4] = {-6188, -1855, 1855, 6188};  // the codebook in units of 2^-12

float half(const void* p) {
  _Float16 v;
  memcpy(&v, p, 2);
  return (float)v;
}

// Row `row` of a matrix of 64-weight groups times x, which is in units of 2^-24.
float row_sum(const uint8_t* codes, const uint8_t* scales, int row, int cols, const int64_t* x, Terms* terms) {
  float total = 0;
  for (int g = row * (cols / 64), end = g + cols / 64; g < end; g++, x += 64) {
    int64_t c = 0;  // units of 2^-36
    for (int at = 0; at < 64; at += 16) {  // a tensor instruction takes 16 neighbouring columns
      Fp16Sum sum(c);
      int64_t any = c, size = c < 0 ? -c : c;
      for (int i = at; i < at + 16; i++) {
        const int64_t w = kCode[codes[16 * (size_t)g + 2 * (i / 8) + i % 2] >> (i / 2 % 4 * 2) & 3], p = w * x[i];
        sum.product(w, x[i]);
        any |= p;
        size += p < 0 ? -p : p;
      }
      // Every partial sum is a multiple of the lowest bit in use and no larger than `size`.
      if (any && size / (any & -any) >= 1 << 24) terms->order++;
      c = sum.result();
    }
    total = fmaf(half(scales + 2 * (size_t)g), (float)c * 0x1p-36f, total);
  }
  return total;
}
}  // namespace

void ring_reference(const uint8_t* record, const uint16_t* a, uint64_t mask, float clamp, float weight, uint16_t* h, float* y, Terms* terms) {
  int64_t x[4096];
  bool nan = false;
  for (int i = 0; i < 768; i++) {
    const float v = half(a + i);
    nan |= v != v;
    x[i] = v != v ? 0 : (int64_t)(v * 0x1p24f);
  }
  float r[4096];
  for (int i = 0; i < 4096; i++) {
    const float v = nan ? NAN : row_sum(record, record + 786432, i, 768, x, terms);
    if (v > 0 && v < 12 * clamp) terms->tanh++;  // from 12 on, tanh is one in FP32 with room to spare
    const float c = v > 0 ? clamp * tanhf(v / clamp) : 0.0f;  // a NaN gives 0, as fmaxf does
    r[i] = c * c * 0.25f;
    if (mask >> i % 64 & 1) r[i] = -r[i];
  }
  for (int step = 1; step < 64; step *= 2)  // the rotation: a Hadamard transform of every 64 values
    for (int i = 0; i < 4096; i++) {
      if (i & step) continue;
      const float low = r[i], high = r[i + step];
      r[i] = low + high, r[i + step] = low - high;
    }
  for (int i = 0; i < 4096; i++) {
    const _Float16 out = (_Float16)(r[i] * 0.125f);
    memcpy(h + i, &out, 2);
    x[i] = (int64_t)((float)out * 0x1p24f);
  }
  for (int i = 0; i < 768; i++) y[i] = row_sum(record + 884736, record + 1671168, i, 4096, x, terms) * weight * 4.0f;
}
