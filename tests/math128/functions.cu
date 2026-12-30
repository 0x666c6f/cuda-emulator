// SPDX-License-Identifier: Apache-2.0
// The functions and operators of _Float128: CUDA source for nvcc and for the emulator. functions PART SEED LOG2 FILE writes the results of 2^LOG2 sets of operands for each of them.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#endif
#include <crt/device_fp128_functions.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#ifdef __FLOAT128_C_SPELLING_ENABLED__
typedef _Float128 Q;
#else
typedef __float128 Q;
#endif
struct Words { uint64_t low, high; };  // the host makes and keeps operands as words, so its own arithmetic has no part in them
struct Random {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  unsigned below(unsigned n) { return unsigned((next() >> 32) * n >> 32); }
};
constexpr uint64_t kSign = 1ull << 63, kFraction = (1ull << 48) - 1;
static Words near(Words v, long long by) {  // the number so many steps away
  const uint64_t low = v.low + uint64_t(by);
  return {low, v.high + (by < 0 ? (low > v.low ? -1 : 0) : (low < v.low ? 1 : 0))};
}
static Words negative(Words v) { return {v.low, v.high ^ kSign}; }
static Words of(double d) {
  uint64_t w;
  memcpy(&w, &d, 8);
  const uint64_t e = w >> 52 & 2047, m = w & (~0ull >> 12);
  return {m << 60, (w & kSign) | (e ? (e + 16383 - 1023) << 48 : 0) | m >> 4};
}

// Zeros, the ends of the format, NaNs, whole numbers and halves, and where functions change their way.
static std::vector<Words> special() {
  std::vector<Words> v;
  const uint64_t top = 0x7FFF000000000000ull;
  for (Words w : {Words{0, 0}, {1, 0}, {2, 0}, {0, 1}, {~0ull, kFraction}, {0, kFraction + 1}, {1, kFraction + 1}, {~0ull, top - 1}, {0, top - 1}, {0, top}, {0, top | 1ull << 47}, {0xDEADBEEF, top | 1ull << 47 | 0x1234}, {1, top}, {0, top | 0x4321},
                  {~0ull, ~kSign}, {0, 0x3F8D000000000000ull}, {0, 0x3F8E000000000000ull}, {0, 0x3FC5000000000000ull}, {0, 0x401E000000000000ull}, {0, 0x403E000000000000ull}, {0, 0x406F000000000000ull}, {0, 0x406E000000000000ull}, {1, 0x406F000000000000ull}})
    v.push_back(w), v.push_back(negative(w));
  for (int i = 1; i <= 64; i++) v.push_back(of(i * .5)), v.push_back(of(-i * .5));
  for (Words at : {Words{0x8469898CC51701B8ull, 0x4000921FB54442D1ull}, {0x8469898CC51701B8ull, 0x3FFF921FB54442D1ull}, {0x8469898CC51701B8ull, 0x3FFE921FB54442D1ull}, {0xF35793C7673007E5ull, 0x3FFE62E42FEFA39Eull}, {0xC908B2FB1366EA95ull, 0x3FFF6A09E667F3BCull},
                   {0xC908B2FB1366EA95ull, 0x3FFE6A09E667F3BCull}, {0xF35793C7673007E5ull, 0x400C62E42FEFA39Eull}, of(11356.), of(11355.137), of(11399.4), of(11432.8), of(11433.5), of(16384.), of(16445.), of(16494.), of(16495.), of(4932.0754489586679), of(4950.), of(4965.),
                   of(4966.), of(.25), of(.125), of(1.75), of(1e-10), of(1e-17), of(1e-20), of(1e-35), of(1e10), of(1e20), of(1e34), of(1e40), of(65536.)})
    for (int i = -2; i <= 2; i++) v.push_back(near(at, i)), v.push_back(negative(near(at, i)));
  return v;
}
static Words any(Random& r, const std::vector<Words>& sp) {  // one draw a statement: compilers order those of one expression as they like
  const int kind = r.below(8);
  const uint64_t low = r.next(), w = r.next();
  if (kind == 0) return {low, w};
  if (kind == 6) {
    const Words v = sp[r.below(unsigned(sp.size()))];
    return near(v, int(r.below(65)) - 32);
  }
  if (kind == 7) {  // near a whole number or a half
    const Words v = of((int(r.below(400)) - 200) * .5);
    const unsigned shift = r.below(64);
    return near(v, (long long)(low >> shift >> 1) * (w & 1 ? 1 : -1));
  }
  const unsigned below = kind == 1 ? 16 : kind == 2 ? 4 : kind == 3 ? 130 : kind == 4 ? 30 : 256, above = kind == 1 ? 14 : kind == 2 ? 4 : kind == 3 ? 3 : kind == 4 ? 120 : 256;
  Words v = {low, (w & (kSign | kFraction)) | uint64_t(16383 - below + r.below(below + above)) << 48};
  const unsigned bits = r.below(4) ? 112 : r.below(113);  // often with few bits
  if (bits < 48) v.low = 0, v.high &= ~(kFraction >> bits);
  else if (bits < 112) v.low &= ~(~0ull >> (bits - 48));
  return v;
}
struct Set { Words x, y, z; long long n; long long m; };
struct Result { Q a, b; };
static std::vector<Set> sets(uint64_t seed, int count, int operands) {
  Random r{seed};
  const std::vector<Words> sp = special();
  std::vector<Set> v(count);
  const size_t s = sp.size();
  for (int i = 0; i < count; i++) {
    Set& p = v[i];
    p.x = any(r, sp), p.y = any(r, sp), p.z = any(r, sp);
    const int kind = r.below(8);
    p.m = (long long)(r.next()) >> r.below(64);
    p.n = kind < 5 ? int(r.below(300)) - 150 : kind == 5 ? int(r.below(80000)) - 40000 : kind == 6 ? int(r.below(260)) - 16512 : int(r.next());
    if (operands == 1) { if (size_t(i) < s) p.x = sp[i]; continue; }
    const unsigned how = r.below(16), step = r.below(5), shift = r.below(64), most = r.below(240);
    const uint64_t w = r.next();
    if (i < 46 * 46) p.x = sp[i % 46], p.y = sp[i / 46], p.z = how < 8 ? sp[w % 46] : p.z;  // zeros, infinities, NaNs and the ends of the format, each with each
    else if (size_t(i) < s * s && i < count / 2) p.x = sp[i % s], p.y = sp[(i / s * 7 + i % s) % s];
    else if (how < 3) p.y = near({p.x.low, p.x.high ^ (w & kSign)}, int(step) - 2);                                                    // all but the same size
    else if (how < 6) p.y = {w >> shift << shift, (p.y.high & (kSign | kFraction)) | ((((p.x.high & ~kSign) >> 48) + most - 120) & 0x7FFF) << 48};  // sizes that meet in a sum
    else if (how < 9 && operands > 2) {                                                                                               // z all but takes x * y away
      const long long e = (long long)(p.x.high >> 48 & 0x7FFF) + (long long)(p.y.high >> 48 & 0x7FFF) - 16383 + int(step) - 2 + (how == 7 ? int(most) - 120 : 0);
      if (e >= 0 && e < 0x7FFF) p.z.high = (p.z.high & (kSign | kFraction)) | uint64_t(e) << 48;
    } else if (how == 10) {  // powers whose rest is about half of the last place
      const Words two = {0, (uint64_t(16383 - 30 + most % 60) << 48) | (w & kSign)};
      p.x = near(two, int(step) - 2), p.y = of((int(shift) - 32) * .5);
    } else if (how == 11 && operands > 2) {  // no number times infinity, and a third operand
      p.x = sp[shift & 1], p.y = sp[18 + (shift >> 1 & 1)], p.z = sp[w % 46];
      if (step & 1) std::swap(p.x, p.y);
    } else if (how == 9)  // which of several NaNs comes out
      for (Words* q : {&p.x, &p.y, &p.z}) {
        const unsigned kind = r.below(6), payload = 1 + r.below(1000);
        if (kind < 4) *q = {kind & 1 ? payload : 0ull, uint64_t(payload & 1) << 63 | (kind & 2 ? 0x7FFF800000000000ull : 0x7FFF000000000000ull) | payload};
      }
  }
  return v;
}

#define ONE(X) X(sqrt) X(sin) X(cos) X(tan) X(asin) X(acos) X(atan) X(exp) X(exp2) X(exp10) X(expm1) X(log) X(log2) X(log10) X(log1p) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh) X(atanh) X(trunc) X(floor) X(ceil) X(round) \
  X(rint) X(fabs)
#define TWO(X) X(pow) X(copysign) X(fmax) X(fmin) X(fdim) X(fmod) X(remainder) X(hypot) X(add) X(sub) X(mul) X(div)
#define WORD(X) X(ilogb, __nv_fp128_ilogb(p.x)) X(isnan, __nv_fp128_isnan(p.x)) X(isunordered, __nv_fp128_isunordered(p.x, p.y)) X(compares, (p.x < p.y) | (p.x <= p.y) << 1 | (p.x > p.y) << 2 | (p.x >= p.y) << 3 | (p.x == p.y) << 4 | (p.x != p.y) << 5) \
  X(to_double, bits(double(settled(p.x)))) X(to_float, bits(float(settled(p.x)))) X(to_int, int(within(p, 31))) X(to_unsigned, (unsigned)within(p, -32)) X(to_long, (long long)within(p, 63)) \
  X(to_unsigned_long, (unsigned long long)within(p, -64)) X(to_bool, bool(p.x))
#define OTHER(X) X(fma, __nv_fp128_fma(p.x, p.y, p.z)) X(ldexp, __nv_fp128_ldexp(p.x, int(p.n))) X(plus, settled(p.x + p.y)) X(minus, settled(p.x - p.y)) X(times, settled(p.x * p.y)) X(over, settled(p.x / p.y)) X(negated, -p.x) X(of_double, settled(Q(real<double>(p.w.high)))) \
  X(of_float, settled(Q(real<float>(unsigned(p.w.high >> 32))))) X(of_int, Q(int(p.m))) X(of_unsigned, Q(unsigned(p.m))) X(of_long, Q(p.m)) X(of_unsigned_long, Q((unsigned long long)p.m))
#define PAIR(X) X(frexp, int e; r.a = __nv_fp128_frexp(p.x, &e); r.b = word(e)) X(modf, r.a = __nv_fp128_modf(p.x, &r.b))

struct Loaded { Q x, y, z; Words w; long long n, m; };
__device__ Q number(Words w) { Q q; memcpy(&q, &w, 16); return q; }
__device__ Q word(long long v) { return number({uint64_t(v), 0}); }
// The operators are the compiler's, and a host's have other words for a NaN and for a whole number that does not fit: 1 stands for such a one.
__device__ Q settled(Q x) { return x != x ? word(1) : x; }
__device__ Q within(const Loaded& p, int bits) {  // a power below that of a whole number with so many bits; below zero: without a sign
  const int e = int(p.w.high >> 48 & 0x7FFF) - 16383;
  return e < (bits < 0 ? -bits : bits) && (bits > 0 || !(p.w.high >> 63) || e < 0) ? p.x : word(1);
}
template <class T> __device__ long long bits(T v) { long long w = 0; memcpy(&w, &v, sizeof v); return w; }
template <class T, class U> __device__ T real(U w) { T v; memcpy(&v, &w, sizeof v); return v; }

template <class F> __global__ void run(const Set* in, Result* out, int count) {
  const int threads = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += threads) {
    out[i] = F()({number(in[i].x), number(in[i].y), number(in[i].z), in[i].x, in[i].n, in[i].m});
  }
}
#define X(name) struct F_##name { __device__ Result operator()(const Loaded& p) const { return {__nv_fp128_##name(p.x), word(0)}; } };
ONE(X)
#undef X
#define X(name) struct F_##name { __device__ Result operator()(const Loaded& p) const { return {__nv_fp128_##name(p.x, p.y), word(0)}; } };
TWO(X)
#undef X
#define X(name, ...) struct F_##name { __device__ Result operator()(const Loaded& p) const { return {word(__VA_ARGS__), word(0)}; } };
WORD(X)
#undef X
#define X(name, ...) struct F_##name { __device__ Result operator()(const Loaded& p) const { return {__VA_ARGS__, word(0)}; } };
OTHER(X)
#undef X
#define X(name, ...) struct F_##name { __device__ Result operator()(const Loaded& p) const { Result r; __VA_ARGS__; return r; } };
PAIR(X)
#undef X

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
  snprintf(head, sizeof head, "%s %d", name, count * results * 16);
  fwrite(head, 1, 64, out);
  for (const Result& x : r) fwrite(&x, 16, results, out);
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
  TWO(X)
#undef X
#define X(name, ...) one<F_##name>(#name, seed, count, 2, 1);
  WORD(X)
#undef X
#define X(name, ...) one<F_##name>(#name, seed, count, 3, 1);
  OTHER(X)
#undef X
#define X(name, ...) one<F_##name>(#name, seed, count, 1, 2);
  PAIR(X)
#undef X
  return fclose(out) ? 3 : 0;
}
