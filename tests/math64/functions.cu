// SPDX-License-Identifier: Apache-2.0
// The <math.h> functions of double: CUDA source for nvcc and for the emulator. functions PART SEED LOG2 FILE writes the results of 2^LOG2 sets of operands for each function.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math.h>
extern "C" __device__ double powi(double, int);
#else
#include "cuda_builtins.h"
#include "device_math64.h"
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Random {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  unsigned below(unsigned n) { return unsigned((next() >> 32) * n >> 32); }
  double from(double a, double b) { return a + (b - a) * (double(next() >> 11) * 0x1p-53); }
};
static double number(uint64_t w) { double v; memcpy(&v, &w, 8); return v; }
static uint64_t word(double v) { uint64_t w; memcpy(&w, &v, 8); return w; }

// Zeros, the ends of the format, NaNs, small whole numbers and halves, and where functions change their way.
static std::vector<double> special() {
  std::vector<double> v;
  for (uint64_t w : {0ull, 1ull, 2ull, 0xFFFFFFFFFFFFFull, 0x10000000000000ull, 0x10000000000001ull, 0x7FEFFFFFFFFFFFFFull, 0x7FF0000000000000ull, 0x7FF8000000000000ull, 0x7FFC0000DEADBEEFull, 0x7FF0000000000001ull,
                     0x7FF4000000001234ull, 0x3CA0000000000000ull, 0x3C90000000000000ull, 0x3E40000000000000ull, 0x41E0000000000000ull, 0x41DFFFFFFFC00000ull, 0x4330000000000000ull, 0x4340000000000000ull})
    v.push_back(number(w)), v.push_back(number(w | 1ull << 63));
  for (int i = 1; i <= 64; i++) v.push_back(i * .5), v.push_back(-i * .5);
  for (double at : {1.4142135623730951, 3.141592653589793, 1.5707963267948966, .7853981633974483, 0.6931471805599453, 709.782712893384, 710.4758600739439, 744.4400719213812, 745.1332191019412, 1022., 1024., 1074.,
                    307.65265556858878, 308.25471555991671, 323.30621534311575, 171.6243769563027, 26.5, 27.226, 38.5, 5.92158, 2.4048255576957728, 3.8317059702075123, 0.8935769662791675, 2.197141326031017,
                    .3, .7, 1.7320508, 8.5, 1e-14, 1e-30, 1e15})
    for (int i = -2; i <= 2; i++) v.push_back(number(word(at) + i)), v.push_back(number((word(at) + i) | 1ull << 63));
  return v;
}
static double any(Random& r, const std::vector<double>& sp) {  // one draw a statement: compilers order those of one expression as they like
  const int kind = r.below(8);
  if (kind == 0) return number(r.next());
  if (kind < 4) { const double most = kind == 1 ? 1 : kind == 2 ? 10 : 800; return r.from(-most, most); }
  if (kind == 6) { const double v = sp[r.below(unsigned(sp.size()))]; return number(word(v) + r.below(65) - 32); }
  const uint64_t e = r.below(kind == 4 ? 80 : kind == 5 ? 56 : 8), w = r.next();
  if (kind == 4) return number(w >> 63 << 63 | (1023 - 40 + e) << 52 | (w & ~0ull >> 12));
  const double by = number((1023 - e) << 52), v = r.from(kind == 5 ? -1 : 0, 1) * by;
  return kind == 5 ? (int(r.below(400)) - 200) * .5 + v : v;
}
struct Set { double x, y, z, t; int n; };
struct Result { double a, b; };
static std::vector<Set> sets(uint64_t seed, int count, int operands) {
  Random r{seed};
  const std::vector<double> sp = special();
  std::vector<Set> v(count);
  const size_t s = sp.size();
  for (int i = 0; i < count; i++) {
    Set& p = v[i];
    p.x = any(r, sp), p.y = any(r, sp), p.z = any(r, sp), p.t = any(r, sp);
    const int kind = r.below(8);
    p.n = kind < 6 ? int(r.below(64)) - 8 : kind == 6 ? int(r.below(5000)) - 2500 : int(r.next());
    if (operands == 1) { if (size_t(i) < s) p.x = sp[i]; continue; }
    if (size_t(i) < s * s && i < count / 2) p.x = sp[i % s], p.y = sp[(i / s * 7 + i % s) % s];
    else if (r.below(3) == 0) p.y = p.x * r.from(-2, 2), p.z = p.x * r.from(-2, 2), p.t = p.z * r.from(-1, 1);
    else if (r.below(6) == 0) p.z = p.x, p.t = p.y;
    else if (r.below(40) == 0)  // which of several NaNs comes out
      for (double* q : {&p.x, &p.y, &p.z, &p.t}) {
        const unsigned kind = r.below(6);
        if (kind < 4) *q = number(uint64_t(kind & 1) << 63 | (kind & 2 ? 0x7FF8000000000000ull : 0x7FF0000000000000ull) | (1 + r.below(1000)));
      }
  }
  return v;
}

#define ONE(X) X(sin) X(cos) X(tan) X(sinpi) X(cospi) X(asin) X(acos) X(atan) X(exp) X(exp2) X(exp10) X(expm1) X(log) X(log2) X(log10) X(log1p) X(logb) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh) X(atanh) \
  X(sqrt) X(rsqrt) X(cbrt) X(rcbrt) X(erf) X(erfc) X(erfcx) X(erfinv) X(erfcinv) X(normcdf) X(normcdfinv) X(lgamma) X(tgamma) X(floor) X(ceil) X(trunc) X(rint) X(nearbyint) X(round) X(j0) X(j1) X(y0) X(y1) \
  X(cyl_bessel_i0) X(cyl_bessel_i1) X(fabs)
#define TWO(X) X(pow) X(atan2) X(fmod) X(remainder) X(hypot) X(rhypot) X(fdim) X(fmax) X(fmin) X(copysign) X(nextafter)
#define OTHER(X) X(norm3d, norm3d(p.x, p.y, p.z)) X(norm4d, norm4d(p.x, p.y, p.z, p.t)) X(rnorm3d, rnorm3d(p.x, p.y, p.z)) X(rnorm4d, rnorm4d(p.x, p.y, p.z, p.t)) X(fma, fma(p.x, p.y, p.z)) \
  X(ldexp, ldexp(p.x, p.n)) X(scalbn, scalbn(p.x, p.n)) X(scalbln, scalbln(p.x, (long)p.n * 3)) X(powi, powi(p.x, p.n)) X(ilogb, ilogb(p.x)) X(lround, whole(lround(p.x))) X(llround, whole(llround(p.x)))       \
  X(lrint, whole(lrint(p.x))) X(llrint, whole(llrint(p.x)))
#define PAIR(X) X(sincos, sincos(p.x, &r.a, &r.b)) X(sincospi, sincospi(p.x, &r.a, &r.b)) X(modf, r.a = modf(p.x, &r.b)) X(frexp, r.a = frexp(p.x, &n); r.b = n) X(remquo, r.a = remquo(p.x, p.y, &n); r.b = n)
__device__ double whole(long long v) { double w; memcpy(&w, &v, 8); return w; }

template <class F> __global__ void run(const Set* in, Result* out, int count) {
  const int threads = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += threads) out[i] = F()(in[i]);
}
#define X(name) struct F_##name { __device__ Result operator()(const Set& p) const { return {name(p.x), 0}; } };
ONE(X)
#undef X
#define X(name) struct F_##name { __device__ Result operator()(const Set& p) const { return {name(p.x, p.y), 0}; } };
TWO(X)
#undef X
#define X(name, ...) struct F_##name { __device__ Result operator()(const Set& p) const { return {double(__VA_ARGS__), 0}; } };
OTHER(X)
#undef X
#define X(name, ...) struct F_##name { __device__ Result operator()(const Set& p) const { Result r; int n; (void)n; __VA_ARGS__; return r; } };
PAIR(X)
#undef X
struct F_jn { __device__ Result operator()(const Set& p) const { return {jn(p.n % 40, p.x), 0}; } };
struct F_yn { __device__ Result operator()(const Set& p) const { return {yn(p.n % 40, p.x), 0}; } };
// Of a vector with nothing but NaNs the answer is one of them, and which one depends on how ptxas laid out the loop: 1 stands for it.
template <class F> __device__ double of_vector(const Set& p, F length) {
  const double* v = &p.x;
  const int n = p.n & 3 ? 4 : 1 + (p.n >> 2 & 3);
  const double r = length(n, v);
  bool all = n > 1;
  for (int i = 0; i < n; i++) all = all && v[i] != v[i];
  return all && r != r ? 1 : r;
}
struct Norm { __device__ double operator()(int n, const double* v) const { return norm(n, v); } };
struct NormBelow { __device__ double operator()(int n, const double* v) const { return rnorm(n, v); } };
struct F_norm { __device__ Result operator()(const Set& p) const { return {of_vector(p, Norm()), 0}; } };
struct F_norm_long {  // up to 40 numbers
  __device__ Result operator()(const Set& p) const {
    double v[40];
    for (int i = 0; i < 40; i++) v[i] = (&p.x)[i % 4] * (1 + i / 4);
    const int n = 1 + (p.n & 1023) % 40;
    const double r = norm(n, v), s = rnorm(n, v);
    return {r != r ? 1 : r, s != s ? 1 : s};
  }
};
struct F_rnorm { __device__ Result operator()(const Set& p) const { return {of_vector(p, NormBelow()), 0}; } };

static FILE* out;
static const char* only;
template <class F> void one(const char* name, uint64_t seed, int count, int operands, int results) {
  if (strcmp(only, "all") && strcmp(only, name)) return;
  const std::vector<Set> v = sets(seed + operands, count, operands);
  std::vector<Result> r(count);
#ifdef __CUDACC__
  Set* a;
  Result* b;
  cudaMalloc(&a, count * sizeof(Set)), cudaMalloc(&b, count * sizeof(Result));
  cudaMemcpy(a, v.data(), count * sizeof(Set), cudaMemcpyHostToDevice);
  run<F><<<64, 256>>>(a, b, count);
  if (cudaMemcpy(r.data(), b, count * sizeof(Result), cudaMemcpyDeviceToHost) != cudaSuccess) { printf("%s: %s\n", name, cudaGetErrorString(cudaGetLastError())); exit(1); }
  cudaFree(a), cudaFree(b);
#else
  emu::run_grid(1, 32, 0, [&] { run<F>(v.data(), r.data(), count); });
#endif
  char head[64] = {};
  snprintf(head, sizeof head, "%s %d", name, count * results * 8);
  fwrite(head, 1, 64, out);
  for (const Result& x : r) fwrite(&x, 8, results, out);
}
int main(int argc, char** argv) {
  if (argc != 5 || !(out = fopen(argv[4], "wb"))) return 2;
  only = argv[1];
#ifndef __CUDACC__
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  const uint64_t seed = strtoull(argv[2], nullptr, 0);
  const int count = 1 << atoi(argv[3]);
#define X(name) one<F_##name>(#name, seed, count, 1, 1);
  ONE(X)
#undef X
#define X(name) one<F_##name>(#name, seed, count, 2, 1);
  TWO(X) X(jn) X(yn) X(norm) X(rnorm)
#undef X
#define X(name, ...) one<F_##name>(#name, seed, count, 2, 1);
  OTHER(X)
#undef X
#define X(name, ...) one<F_##name>(#name, seed, count, 2, 2);
  PAIR(X) X(norm_long, 0)
#undef X
  return fclose(out) ? 3 : 0;
}
