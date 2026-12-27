// SPDX-License-Identifier: Apache-2.0
// The inputs of three K04 tests in Sparkplug's tests/prefill.rs and what every output must be. One value after the other: no
// kernel code, no emulator, no threads. The quantizers are those of sparkplug-format, written again from its source.
// Usage: oracle FORMAT N K ROWS PREFIX EPILOGUE:FAULT:FILL... It prints how far each answer is from the reference backend's.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {
using std::vector;
using Bytes = vector<uint8_t>;
enum { INT4, MXFP8, BF16 };
enum { NONE = 0, ADD = 2, WHT64 = 3, F32 = 4, HALF = 5 };
enum { CLEAN, TAIL, AGAIN, STALE, SCALE, FETCH, GROUP, ROTATION, PAIRS, ADDEND, ROUND, BATCH };  // check.py has the edits

void need(bool ok, const char* what) {
  if (!ok) fprintf(stderr, "oracle: %s\n", what), exit(2);
}
template <class T, class F>
T as(F f) {
  static_assert(sizeof(T) == sizeof(F), "");
  T t;
  memcpy(&t, &f, sizeof t);
  return t;
}

// --- numbers: nearest, ties to even
uint16_t bf16(float x) {
  const uint32_t b = as<uint32_t>(x);
  return uint16_t((b + 0x7FFFu + (b >> 16 & 1u)) >> 16);
}
float bf16_value(uint16_t h) { return as<float>(uint32_t(h) << 16); }
uint32_t minifloat(float x, int mantissa, int bias) {  // a finite value inside the format's range
  const double a = fabs(double(x));
  const uint32_t sign = signbit(x) ? 1u << (mantissa + (bias == 7 ? 4 : 5)) : 0u;
  if (a == 0) return sign;
  const int e = std::max(ilogb(a), 1 - bias);
  // The hidden bit adds one to the exponent field, and a carry out of the mantissa another.
  return sign | ((uint32_t(e + bias - 1) << mantissa) + uint32_t(nearbyint(ldexp(a, mantissa - e))));
}
float fp16_value(uint32_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  return float((h >> 15 ? -1 : 1) * (e ? ldexp(1024 + m, e - 25) : ldexp(m, -24)));
}
float e4m3_value(uint32_t c) {
  const int e = c >> 3 & 15, m = c & 7;
  return float((c >> 7 ? -1 : 1) * (e ? ldexp(8 + m, e - 10) : ldexp(m, -9)));
}

// --- tests/prefill.rs
float noise(uint64_t i) { return float((i * 2654435761ull >> 7) % 20001) / 10000.0f - 1.0f; }

struct Matrix {
  int format, n, k, unit;  // q in units of 2^-unit
  vector<int32_t> q;       // INT4: code less zero point
  vector<float> scale;     // [n, k / 32]
  Bytes stored;
  uint64_t stride = 0;
};

// Code e of lane l of an A operand: two columns, rows r and r + 8, the next eight columns
void place(Bytes& to, size_t tile, int bits, int r, int c, uint32_t code) {
  const int element = c % 2 + 2 * (r / 8) + 4 * (c / 8 % 2);
  const size_t word = size_t(c / 16) * 32 + r % 8 * 4 + c % 8 / 2;
  to[tile + word * bits + element * bits / 8] |= uint8_t(code << element * bits % 8);
}

void int4_group(const float* w, uint8_t* code, int& zero, uint16_t& scale) {
  const float tried[8] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.76f};
  float low = 0, high = 0, least = 0;
  for (int c = 0; c < 32; c++) low = std::min(low, w[c]), high = std::max(high, w[c]);
  for (int i = 0; i < 8; i++) {
    const uint16_t bits = bf16(std::max((high - low) * tried[i] / 15.0f, 0x1p-126f));
    const float s = bf16_value(bits), z = std::min(std::max(nearbyintf(-low * tried[i] / s), 0.0f), 15.0f);
    float err = 0, v[32];
    for (int c = 0; c < 32; c++) {
      v[c] = std::min(std::max(nearbyintf(w[c] / s) + z, 0.0f), 15.0f);
      const float d = (v[c] - z) * s - w[c];
      err += d * d;
    }
    if (i && !(err < least)) continue;
    least = err, zero = int(z), scale = bits;
    for (int c = 0; c < 32; c++) code[c] = uint8_t(v[c]);
  }
}

Matrix matrix(int format, int n, int k) {
  const int G = k / 32;
  Matrix m{format, n, k, format == INT4 ? 0 : format == MXFP8 ? 9 : 26, vector<int32_t>(size_t(n) * k), vector<float>(size_t(n) * G, 1.0f), {}, 0};
  if (format != BF16) m.stride = (uint64_t(G) * (format == INT4 ? 296 : 528) + 127) / 128 * 128;
  m.stored.resize(format == BF16 ? size_t(n) * k * 2 : n / 16 * m.stride);
  for (int i = 0; i < n; i++)
    for (int g = 0; g < G; g++) {
      const size_t tile = i / 16 * m.stride, first = size_t(i) * k + g * 32;
      const int r = i % 16;
      float w[32], top = 0;
      for (int c = 0; c < 32; c++) w[c] = noise(first + c) * 0.05f * (1.0f + float(i % 7)) * (1.0f + float(g % 3)), top = std::max(top, fabsf(w[c]));
      int32_t* q = &m.q[first];
      float& s = m.scale[size_t(i) * G + g];
      if (format == INT4) {
        uint8_t code[32];
        int zero;
        uint16_t bits;
        int4_group(w, code, zero, bits);
        for (int c = 0; c < 32; c++) place(m.stored, tile, 4, r, g * 32 + c, code[c]), q[c] = code[c] - zero;
        s = bf16_value(bits);
        memcpy(&m.stored[tile + G * 256 + g * 32 + r * 2], &bits, 2);
        m.stored[tile + G * 288 + g * 8 + r / 2] |= uint8_t(zero << r % 2 * 4);
        for (int c = 0; c < 32; c++) need(fabsf(float(q[c]) * s - w[c]) <= 0.3f * 15.0f * s, "an INT4 code far from its weight");
      } else if (format == MXFP8) {
        int e;  // the smallest power of two that is not below top / 448
        const float half = frexpf(top / 448.0f, &e);
        e = top == 0 ? -126 : std::max(half == 0.5f ? e - 1 : e, -126);
        s = ldexpf(1.0f, e);
        for (int c = 0; c < 32; c++) {
          const uint32_t code = minifloat(std::min(std::max(w[c] / s, -448.0f), 448.0f), 3, 7);
          place(m.stored, tile, 8, r, g * 32 + c, code);
          q[c] = int32_t(ldexpf(e4m3_value(code), 9));
          need(fabsf(e4m3_value(code) * s - w[c]) <= top / 16.0f, "an E4M3 code far from its weight");
        }
        m.stored[tile + G * 512 + g * 16 + r] = uint8_t(e + 127);
      } else {
        for (int c = 0; c < 32; c++) {
          const uint16_t bits = bf16(w[c]);
          const float units = ldexpf(bf16_value(bits), m.unit);
          q[c] = int32_t(units);
          need(float(q[c]) == units, "a BF16 weight that is no multiple of its unit");
          memcpy(&m.stored[(first + c) * 2], &bits, 2);
        }
      }
    }
  return m;
}

constexpr int kUnit = 21;  // activations in units of 2^-21

int64_t sum(const int32_t* q, const int32_t* x, int count) {
  int64_t s = 0;
  for (int c = 0; c < count; c++) s += int64_t(q[c]) * x[c];
  return s;
}
// One rounding of what was there and the exact sum of 16 products. This is the emulator's reading of `mma` (emu/mma_exact.h).
float step(float before, int64_t products) {
  need(fabsf(before) < 0x1p62f && llabs(products) < 1ll << 62, "a sum of more than 62 bits");
  return float(int64_t(before) + products);
}

// The FP32 sums in the order of the kernel, or in that of the reference backend: GroupMatrix::matvec, and dot for BF16.
vector<float> product(const Matrix& m, const vector<int32_t>& x, int rows, int fault, bool reference) {
  const int G = m.k / 32;
  const float unit = ldexpf(1.0f, -(m.unit + kUnit));
  vector<float> y(size_t(rows) * m.n);
  vector<int32_t> fetched;
  for (int i = 0; i < m.n; i++) {
    const int32_t* q = &m.q[size_t(i) * m.k];
    if (fault == FETCH && i % 16 < 8) {
      fetched.assign(q, q + m.k);
      for (int c = 0; c < m.k; c++)
        if (c % 32 >= 24) fetched[c] = q[c - 8];
      q = fetched.data();
    }
    for (int r = 0; r < rows; r++) {
      const int32_t* v = &x[size_t(r) * m.k];
      float total = 0;
      for (int g = 0; g < G; g++) {
        const int32_t *a = q + g * 32, *b = v + g * 32;
        if (reference) {
          float sums = m.format == BF16 ? total : 0.0f;
          for (int c = 0; c < 32; c++) sums += ldexpf(float(a[c]), -m.unit) * ldexpf(float(b[c]), -kUnit);
          total = m.format == BF16 ? sums : total + m.scale[size_t(i) * G + g] * sums;
          continue;
        }
        const float sums = step(step(m.format == BF16 ? total : 0.0f, sum(a, b, 16)), sum(a + 16, b + 16, 16));
        const int row = fault == SCALE && i % 16 >= 8 ? i - 8 : i;
        const int group = fault == STALE && g >= 4 && g / 4 * 4 + 4 > G ? g - 4 : g;
        total = m.format == BF16 ? sums : fmaf(m.scale[size_t(row) * G + group], sums * unit, total);
      }
      y[size_t(r) * m.n + i] = reference || m.format != BF16 ? total : total * unit;
    }
  }
  return y;
}

void rotate(float* v, bool fault) {
  for (int i = 0; i < 64; i++)
    if (0x9E3779B97F4A7C15ull >> i & 1) v[i] = -v[i];
  for (int h = 1; h < 64; h *= 2)
    for (int j = 0; j < 64; j++)
      if (!(j & h)) {
        const float a = v[j], b = v[j + h];
        v[j] = a + b, v[j + h] = fault && h > 1 && j % 2 ? b - a : a - b;
      }
  for (int i = 0; i < 64; i++) v[i] *= 0.125f;
}

// What is stored, from the sums, and its values as numbers
Bytes finish(vector<float> y, int n, int rows, int epilogue, int fault, vector<float>& values) {
  if (epilogue == WHT64)
    for (size_t i = 0; i < y.size(); i += 64) rotate(&y[i], fault == ROTATION);
  Bytes out(y.size() * (epilogue == F32 ? 4 : 2));
  values.resize(y.size());
  for (int r = 0; r < rows; r++)
    for (int i = 0; i < n; i++) {
      const size_t at = size_t(r) * n + i;
      int from = i;
      if (fault == PAIRS && i % 16 >= 8) from = i ^ 2;
      float v = y[size_t(r) * n + from];
      if (epilogue == ADD) v += bf16_value(bf16(noise(size_t(r) * n + (fault == ADDEND ? i / 16 * 16 + i % 4 : i) + 99) * 3.0f));
      if (epilogue == F32) {
        memcpy(&out[at * 4], &v, 4), values[at] = v;
        continue;
      }
      const bool half = epilogue == HALF || epilogue == WHT64;
      const uint16_t bits = half ? uint16_t(minifloat(v, 10, 15)) : bf16(v);
      need(!half || fabsf(v) < 65504, "a value outside FP16");
      memcpy(&out[at * 2], &bits, 2), values[at] = half ? fp16_value(bits) : bf16_value(bits);
    }
  return out;
}

double worst_row(const vector<float>& y, const vector<float>& r, int n) {
  double worst = 0;
  for (size_t i = 0; i < y.size(); i += n) {
    double num = 0, den = 0;
    for (int j = 0; j < n; j++) need(isfinite(r[i + j]), "a reference that is not finite"), num += pow(double(y[i + j]) - r[i + j], 2), den += pow(r[i + j], 2);
    need(den > 0, "a row of zeros in the reference");
    worst = std::max(worst, sqrt(num / den));
  }
  return worst;
}

void save(const std::string& name, const Bytes& data) {
  FILE* f = fopen(name.c_str(), "wb");
  need(f && fwrite(data.data(), 1, data.size(), f) == data.size() && !fclose(f), "cannot write");
}
}  // namespace

int main(int argc, char** argv) {
  need(argc > 6, "arguments");
  const int format = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]), rows = atoi(argv[4]);
  const std::string prefix = argv[5];
  const Matrix m = matrix(format, n, k);
  Bytes xb(size_t(rows) * k * 2), addb(size_t(rows) * n * 2);
  vector<int32_t> x(size_t(rows) * k);
  for (size_t i = 0; i < x.size(); i++) {
    const uint16_t bits = bf16(noise(i + 7 * size_t(n)) * (i % 97 == 3 ? 40.0f : 1.0f));
    memcpy(&xb[i * 2], &bits, 2);
    const float units = ldexpf(bf16_value(bits), kUnit);
    x[i] = int32_t(units);
    need(float(x[i]) == units, "an activation that is no multiple of its unit");
  }
  for (size_t i = 0; i < addb.size() / 2; i++) {
    const uint16_t bits = bf16(noise(i + 99) * 3.0f);
    memcpy(&addb[i * 2], &bits, 2);
  }
  save(prefix + ".w", m.stored), save(prefix + ".x", xb), save(prefix + ".add", addb);

  const vector<float> reference = product(m, x, rows, CLEAN, true);
  vector<float> clean;
  for (int arg = 6; arg < argc; arg++) {
    int epilogue, fault, fill;
    need(sscanf(argv[arg], "%d:%d:%d", &epilogue, &fault, &fill) == 3, "EPILOGUE:FAULT:FILL");
    vector<float> y;
    if (fault == TAIL || fault == AGAIN) {
      vector<int32_t> other = x;
      for (int r = 0; r < rows; r++)
        for (int c = 0; c < k; c++) {
          if (fault == TAIL && k % 64 && c >= k - 32) other[size_t(r) * k + c] = 0;
          if (fault == AGAIN) other[size_t(r) * k + c] = x[size_t(r % 144) * k + c];
        }
      y = product(m, other, rows, fault, false);
    } else if (fault == STALE || fault == SCALE || fault == FETCH) {
      y = product(m, x, rows, fault, false);
    } else {
      if (clean.empty()) clean = product(m, x, rows, CLEAN, false);
      y = clean;
    }
    vector<uint8_t> silent(rows);  // rows that nobody writes
    for (int r = 0; r < rows; r++) {
      const int block = r / 144 * 144, live = std::min(rows - block, 144), whole = live / 8 * 8, at = r - block;
      if (fault == ROUND && live > 72) {  // the second 72 rows of a block, zeros behind the last, go over the first
        silent[r] = at >= 72;
        for (int i = 0; i < n && at < 72; i++) y[size_t(r) * n + i] = at + 72 < live ? clean[size_t(r + 72) * n + i] : 0.0f;
      }
      if (fault == BATCH && at >= whole) {  // no sums; the rotation writes the zeros of a round that has a whole batch
        silent[r] = epilogue != WHT64 || at / 72 * 72 >= whole;
        for (int i = 0; i < n; i++) y[size_t(r) * n + i] = 0.0f;
      }
    }
    vector<float> values, want;
    Bytes out = finish(y, n, rows, epilogue, fault, values);
    const int size = epilogue == F32 ? 4 : 2, missing = fault == GROUP && n >= 256 ? n / 256 * 256 : n;
    for (int r = 0; r < rows; r++) {
      uint8_t* row = &out[size_t(r) * n * size];
      const int from = silent[r] ? 0 : missing;
      memset(row + from * size, fill, size_t(n - from) * size);
    }
    save(prefix + "." + argv[arg] + ".y", out);
    finish(reference, n, rows, epilogue, CLEAN, want);
    printf("%s %.3e\n", argv[arg], fault ? 0.0 : worst_row(values, want, n));
  }
}
