// SPDX-License-Identifier: Apache-2.0 AND MIT
// W25's codebook and packing are from spark.cu, Copyright (c) 2026 Andre Ginja, MIT License.
//
// One route of a W25 expert, from the record's definition (Sparkplug docs/WEIGHT_FORMAT.md 6.5), and one token's
// reduction. The order of the sums is read off k_expert_line and k_expert_reduce. Shares no code with the kernels or the
// emulator. Tensor products are integers.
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
  float sums[8] = {};  // a line of codes is eight groups, and each of its places adds up on its own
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
    const float scale = half(scales + 2 * ((size_t)row * groups + g)), value = (float)c * 0x1p-36f;
    const float scaled = scale * value, before = sums[g % 8];
    sums[g % 8] = before + scaled;
    open->fused += fmaf(scale, value, before) != sums[g % 8];
  }
  return ((sums[0] + sums[1]) + (sums[4] + sums[5])) + ((sums[2] + sums[3]) + (sums[6] + sums[7]));
}

// Rounds to nearest, ties to even. `v` is finite and far from overflow.
uint16_t bfloat(float v) {
  uint32_t b;
  memcpy(&b, &v, 4);
  const uint32_t rest = b & 0xFFFF;
  b >>= 16;
  return (uint16_t)(b + (rest > 0x8000 || (rest == 0x8000 && b % 2)));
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
    const float c = v > 0 ? clamp * tanhf(v / clamp) : 0.0f;  // a NaN gives 0, as fmaxf does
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

void reference_norm(const float* y, uint32_t top_k, const uint16_t* weight, float eps, uint16_t* out, Open* open) {
  float total[768] = {};
  for (uint32_t s = 0; s < top_k; s++)
    for (int i = 0; i < 768; i++) total[i] += y[s * 768 + i];
  uint16_t other[768];
  for (int pass = 0; pass < 2; pass++) {
    const bool fused = pass == 0;
    float square[256] = {};  // a thread has three columns
    for (int i = 0; i < 768; i++) square[i % 256] = fused ? fmaf(total[i], total[i], square[i % 256]) : square[i % 256] + total[i] * total[i];
    float mean = 0;
    for (int warp = 0; warp < 256; warp += 32) {
      for (int half = 16; half; half /= 2)
        for (int i = 0; i < half; i++) square[warp + i] += square[warp + i + half];
      mean += square[warp];
    }
    const float r = 1.0f / sqrtf(mean / 768.0f + eps);
    for (int i = 0; i < 768; i++) {
      const uint32_t bits = (uint32_t)weight[i] << 16;
      float w;
      memcpy(&w, &bits, 4);
      (fused ? other : out)[i] = bfloat(total[i] * r * w);
    }
  }
  for (int i = 0; i < 768; i++) open->norm += out[i] != other[i];
}
