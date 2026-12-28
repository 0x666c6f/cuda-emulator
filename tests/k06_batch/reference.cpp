// SPDX-License-Identifier: Apache-2.0 AND MIT
// W25's codebook and packing are from spark.cu, Copyright (c) 2026 Andre Ginja, MIT License.
//
// One route of a W25 expert, from the record's definition (Sparkplug docs/WEIGHT_FORMAT.md 6.5) and the summation order
// that the head of k06_batch.cu states. Shares no code with the kernel or the emulator. Tensor products are integers.
#include "reference.h"

#include "../mma_gb10/fp16_sum.h"

#include <math.h>
#include <string.h>

namespace {
constexpr int64_t kCode[4] = {-6188, -1855, 1855, 6188};  // the codebook in units of 2^-12

float half(const uint8_t* p) {
  _Float16 v;
  memcpy(&v, p, 2);
  return (float)v;
}

// Row `row` of a matrix of 64-weight groups times x, which is in units of 2^-24.
float row_sum(const uint8_t* codes, const uint8_t* scales, int row, int cols, const int64_t* x, Open* open) {
  float sums[8] = {};
  const int groups = cols / 64;
  for (int g = 0; g < groups; g++) {
    const uint8_t* bytes = codes + 16 * ((size_t)row * groups + g);
    int64_t c = 0;  // units of 2^-36
    for (int u = 0; u < 4; u++) {  // the group's four tensor instructions, chained from zero
      Fp16Sum sum(c);
      int64_t any = c, size = c < 0 ? -c : c;
      for (int i = 0; i < 64; i++) {
        if (i / 2 % 4 != u) continue;
        const int64_t w = kCode[bytes[2 * (i / 8) + i % 2] >> (2 * u) & 3], p = w * x[64 * g + i];
        sum.product(w, x[64 * g + i]);
        any |= p;
        size += p < 0 ? -p : p;
      }
      // Every partial sum is a multiple of the lowest bit in use and no larger than `size`.
      if (any && size / (any & -any) >= 1 << 24) open->order++;
      c = sum.result();
    }
    const float scaled = half(scales + 2 * ((size_t)row * groups + g)) * ((float)c * 0x1p-36f);
    sums[g % 8] += scaled;
  }
  return ((sums[0] + sums[1]) + (sums[4] + sums[5])) + ((sums[2] + sums[3]) + (sums[6] + sums[7]));
}
}  // namespace

void reference(const uint8_t* record, const uint16_t* a, uint64_t mask, float clamp, float weight, uint16_t* h, float* y, Open* open) {
  int64_t x[4096];
  bool nan = false;
  for (int i = 0; i < 768; i++) {
    const float v = half((const uint8_t*)(a + i));
    nan |= v != v;
    x[i] = v != v ? 0 : (int64_t)(v * 0x1p24f);
  }
  float r[4096];
  for (int i = 0; i < 4096; i++) {
    const float v = nan ? NAN : row_sum(record, record + 786432, i, 768, x, open);
    if (v > 0 && v < 12 * clamp) open->tanh++;  // from 12 on, tanh is one in FP32 with room to spare
    const float c = v > 0 ? clamp * tanhf(v / clamp) : 0.0f;
    r[i] = c * c * 0.25f;
  }
  for (int i = 0; i < 4096; i++) {
    float sum = 0;
    for (int j = 0; j < 64; j++) {
      const bool minus = (mask >> j & 1) ^ __builtin_parity(i % 64 & j);
      sum += minus ? -r[i / 64 * 64 + j] : r[i / 64 * 64 + j];
    }
    const _Float16 out = (_Float16)(sum * 0.125f);
    memcpy(h + i, &out, 2);
    x[i] = (int64_t)((float)out * 0x1p24f);
  }
  for (int i = 0; i < 768; i++) {
    const float v = row_sum(record + 884736, record + 1671168, i, 4096, x, open);
    y[i] = v * weight * 4.0f;
  }
}
