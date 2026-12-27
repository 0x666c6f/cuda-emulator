// SPDX-License-Identifier: Apache-2.0
// The inputs of Sparkplug's P-11 test (crates/sparkplug-cuda/tests/gdp.rs) and what the mixer's equations make of them, one
// row after the other in FP64. No code of a kernel or of the emulator, and no threads, passes, ring or records.
//   expected     writes shared-* and, for each case i, i-*: raw little-endian bytes, FP32 or BF16.
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Floats = std::vector<float>;
const size_t H = 24, K = 128, V = 64, N = 3, D = 3072;
const size_t Q = H * K, KS = Q * N, CH = Q + KS + H * N * V, OUT = H * V, WIDTH = CH + OUT;
struct Case { size_t rows, start; float loud; } const kCases[] = {
    {16, 48, 1}, {17, 63, 1}, {31, 7, 1}, {70, 1000001, 1}, {70, 15, 100}, {40, 33, 1e4f}, {33, 0, 1e30f}};

uint16_t bf16(float x) {  // to nearest, a tie to even
  uint32_t b;
  memcpy(&b, &x, 4);
  return (uint16_t)((b + 0x7FFF + (b >> 16 & 1)) >> 16);
}
float wide(uint16_t h) {
  const uint32_t b = (uint32_t)h << 16;
  float x;
  memcpy(&x, &b, 4);
  return x;
}
float f(size_t i, float s) { return (float)(i * 2654435761u % 1000) / 1000.0f * s - s / 2.0f; }
Floats gen(size_t n, size_t off, float s, float bias) {
  Floats v(n);
  for (size_t i = 0; i < n; i++) v[i] = wide(bf16(bias + f(i + off, s)));
  return v;
}

void save(const std::string& name, const void* from, size_t bytes) {
  FILE* file = fopen(name.c_str(), "wb");
  if (!file || fwrite(from, 1, bytes, file) != bytes || fclose(file)) { perror(name.c_str()); exit(1); }
}
void save(const std::string& name, const Floats& v) { save(name, v.data(), v.size() * 4); }
void save16(const std::string& name, const Floats& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); i++) h[i] = bf16(v[i]);
  save(name, h.data(), h.size() * 2);
}

double sigmoid(double x) { return 1 / (1 + exp(-x)); }
double silu(double x) { return x * sigmoid(x); }
// The one thing of FP32 the answer depends on: a sum of squares past its range is infinite, and the vector becomes zero.
double scale(const double* v, size_t n, double mean, double eps) {
  double sum = 0;
  for (size_t i = 0; i < n; i++) sum += v[i] * v[i];
  return sum > FLT_MAX ? 0 : 1 / sqrt(sum / mean + eps);
}

int main() {
  const Floats beta = gen((H + H * N) * D, 3, 0.1f, 0), conv = gen(CH * 4, 5, 1, 0), decay = gen(2 * H, 11, 1, 0), norm = gen(OUT, 0, 0.2f, 1);
  Floats s0(H * V * K);
  for (size_t i = 0; i < s0.size(); i++) s0[i] = f(i + 13, 0.2f);
  save16("shared-decay_beta", beta); save16("shared-conv", conv); save16("shared-decay_params", decay); save16("shared-o_norm", norm);
  save("shared-S", s0);
  for (size_t c = 0; c < sizeof kCases / sizeof *kCases; c++) {
    const Case& t = kCases[c];
    const std::string name = std::to_string(c) + "-";
    const Floats u = gen(t.rows * WIDTH, 0, 2 * t.loud, 0), x = gen(t.rows * D, 7, 1, 0), before = gen(CH * 3, 17, 2 * t.loud, 0);
    save16(name + "u", u); save16(name + "x", x); save16(name + "before", before);
    std::vector<double> S(s0.begin(), s0.end()), raw(CH);
    Floats reads, out, window(before);
    for (size_t r = 0; r < t.rows; r++) {
      const float *ur = &u[r * WIDTH], *xr = &x[r * D];
      for (size_t i = 0; i < CH; i++) {
        float* w = &window[i * 3];
        raw[i] = silu((double)w[0] * conv[i * 4] + (double)w[1] * conv[i * 4 + 1] + (double)w[2] * conv[i * 4 + 2] + (double)ur[i] * conv[i * 4 + 3]);
        w[0] = w[1]; w[1] = w[2]; w[2] = ur[i];
      }
      const auto gate = [&](size_t row) {
        double sum = 0;
        for (size_t i = 0; i < D; i++) sum += (double)beta[row * D + i] * xr[i];
        return sum;
      };
      const Floats held(S.begin(), S.end());
      for (size_t h = 0; h < H; h++) {
        double* s = &S[h * V * K];
        const double e = exp(-exp(decay[h]) * log1p(exp(gate(h) + decay[H + h])));
        for (size_t i = 0; i < V * K; i++) s[i] *= e;
        for (size_t j = 0; j < N; j++) {
          const double *k = &raw[Q + (h * N + j) * K], *v = &raw[Q + KS + (h * N + j) * V];
          const double unit = scale(k, K, 1, 1e-6), step = sigmoid(gate(H + h * N + j));
          for (size_t a = 0; a < V; a++) {
            double held = 0;
            for (size_t b = 0; b < K; b++) held += s[a * K + b] * (k[b] * unit);
            const double move = (v[a] - held) * step;
            for (size_t b = 0; b < K; b++) s[a * K + b] += move * (k[b] * unit);
          }
        }
        const double *q = &raw[h * K], unit = scale(q, K, 1, 1e-6) / sqrt((double)K);
        double y[V];
        for (size_t a = 0; a < V; a++) {
          double read = 0;
          for (size_t b = 0; b < K; b++) read += s[a * K + b] * (q[b] * unit);
          y[a] = read * silu(ur[CH + h * V + a]);
          reads.push_back((float)y[a]);
        }
        const double rms = scale(y, V, V, 1e-5);
        for (size_t a = 0; a < V; a++) out.push_back((float)(y[a] * rms * norm[h * V + a]));
      }
      if (r == 63 - t.start % 64) {  // the state at the first position on the grid of 64, and that of the row before
        save(name + "grid-S", Floats(S.begin(), S.end())); save16(name + "grid-window", window); save(name + "grid-early", held);
      }
    }
    save(name + "S", Floats(S.begin(), S.end())); save16(name + "window", window); save(name + "reads", reads); save(name + "out", out);
  }
}
