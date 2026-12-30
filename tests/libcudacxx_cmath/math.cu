// SPDX-License-Identifier: Apache-2.0
// The functions of <cuda/std/cmath> and those of cuda::std::complex<float> in a kernel: the same source for nvcc on a GB10 and for the emulator. README.md has the commands.
//   math [FOLDER]    a line for each function: its name, a digest of all answers, and one of those without a NaN in the input and with any NaN as one word. With FOLDER also the answers, four words each
// With CMATH_STAND_IN it takes the functions of stand_in/ in place of a toolkit's libcu++: those that hand on to one builtin.
#ifndef CMATH_STAND_IN
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda/std/complex>
#endif
#include <cuda/std/cmath>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cs = cuda::std;
struct Words { uint32_t a, b, c, d; };
struct In { float x, y, z, w; int n; double p, q, r; };

__host__ __device__ inline float number(uint32_t w) { float v; memcpy(&v, &w, 4); return v; }
__host__ __device__ inline uint32_t word(float v) { uint32_t w; memcpy(&w, &v, 4); return w; }
__host__ __device__ inline Words out(float v) { return {word(v), 0u, 0u, 0u}; }
__host__ __device__ inline Words out(float v, float u) { return {word(v), word(u), 0u, 0u}; }
__host__ __device__ inline Words out(float v, int n) { return {word(v), 0u, uint32_t(n), 0u}; }
__host__ __device__ inline Words out(long long v) { return {0u, 0u, uint32_t(v), uint32_t((unsigned long long)v >> 32)}; }
__host__ __device__ inline Words out(double v) { uint64_t w; memcpy(&w, &v, 8); return {uint32_t(w), uint32_t(w >> 32), 0u, 0u}; }
__host__ __device__ inline Words out(double v, double u) { const Words a = out(v), b = out(u); return {a.a, a.b, b.a, b.b}; }
__host__ __device__ inline Words out(double v, int n) { const Words a = out(v); return {a.a, a.b, uint32_t(n), 0u}; }

// The first 4,096 inputs are pairs of 64 special words. After them a third has any bits, a third an exponent near 0, and a third is a round number, for ties and exact results.
__host__ __device__ inline uint32_t special(uint32_t i) {
  const uint32_t w[32] = {0x00000000u, 0x00000001u, 0x00400000u, 0x007FFFFFu, 0x00800000u, 0x00800001u, 0x33800000u, 0x34000000u, 0x3E800000u, 0x3EFFFFFFu, 0x3F000000u, 0x3F000001u, 0x3F7FFFFFu, 0x3F800000u,
                          0x3F800001u, 0x3FC00000u, 0x40000000u, 0x40200000u, 0x40400000u, 0x40490FDBu, 0x42B17218u, 0x42CFF1B5u, 0x4AFFFFFFu, 0x4B800000u, 0x4F000000u, 0x5F000000u, 0x7E800000u, 0x7F7FFFFFu,
                          0x7F800000u, 0x7F800001u, 0x7FC00000u, 0x7FFFFFFFu};
  return w[i & 31u] | (i & 32u) << 26;
}
__host__ __device__ inline uint32_t mix(uint32_t v) { v ^= v >> 16; v *= 0x85EBCA6Bu; v ^= v >> 13; v *= 0xC2B2AE35u; return v ^ v >> 16; }
__host__ __device__ inline float drawn(uint32_t i, uint32_t k) {
  const uint32_t r = mix(i * 4u + k + 0x9E3779B9u), kind = i % 3u;
  return kind == 0u ? number(r) : kind == 1u ? number((r & 0x807FFFFFu) | (112u + (r >> 23 & 255u) % 24u) << 23) : float(int(r % 2001u) - 1000) * 0.25f;
}
// The same for FP64
__host__ __device__ inline double wide(uint64_t w) { double v; memcpy(&v, &w, 8); return v; }
__host__ __device__ inline double wide_special(uint32_t i) {
  const uint64_t w[32] = {0x0000000000000000u, 0x0000000000000001u, 0x0008000000000000u, 0x000FFFFFFFFFFFFFu, 0x0010000000000000u, 0x0010000000000001u, 0x3CA0000000000000u, 0x3E50000000000000u,
                          0x3FD0000000000000u, 0x3FDFFFFFFFFFFFFFu, 0x3FE0000000000000u, 0x3FE0000000000001u, 0x3FEFFFFFFFFFFFFFu, 0x3FF0000000000000u, 0x3FF0000000000001u, 0x3FF8000000000000u,
                          0x4000000000000000u, 0x4004000000000000u, 0x4008000000000000u, 0x400921FB54442D18u, 0x40862E42FEFA39EFu, 0x40874910D52D3051u, 0x432FFFFFFFFFFFFFu, 0x4340000000000000u,
                          0x41E0000000000000u, 0x43E0000000000000u, 0x5FE0000000000000u, 0x7FEFFFFFFFFFFFFFu, 0x7FF0000000000000u, 0x7FF0000000000001u, 0x7FF8000000000000u, 0x7FFFFFFFFFFFFFFFu};
  return wide(w[i & 31u] | uint64_t(i & 32u) << 58);
}
__host__ __device__ inline double wide_drawn(uint32_t i, uint32_t k) {
  const uint64_t r = uint64_t(mix(i * 4u + k + 0x51ED270Bu)) << 32 | mix(i * 4u + k + 0xC2B2AE35u);
  const uint32_t kind = i % 3u;
  return kind == 0u ? wide(r) : kind == 1u ? wide((r & 0x800FFFFFFFFFFFFFu) | uint64_t(1008u + (r >> 52 & 1023u) % 24u) << 52) : double(int(uint32_t(r) % 2001u) - 1000) * 0.25;
}
__host__ __device__ inline In input(uint32_t i) {
  In v;
  if (i < 4096u) v.x = number(special(i)), v.y = number(special(i >> 6)), v.z = number(special(i * 7u + 3u)), v.w = number(special(i * 11u + 5u));
  else v.x = drawn(i, 0), v.y = drawn(i, 1), v.z = drawn(i, 2), v.w = drawn(i, 3);
  v.n = int(mix(i + 77u) % 601u) - 300;
  if (i < 4096u) v.p = wide_special(i), v.q = wide_special(i >> 6), v.r = wide_special(i * 7u + 3u);
  else v.p = wide_drawn(i, 0), v.q = wide_drawn(i, 1), v.r = wide_drawn(i, 2);
  return v;
}

#define ONE(name) X(name, out(cs::name(v.x))) X(fp64_##name, out(cs::name(v.p)))
#define TWO(name) X(name, out(cs::name(v.x, v.y))) X(fp64_##name, out(cs::name(v.p, v.q)))
#define TIMES(name) X(name, out(cs::name(v.x, v.n))) X(fp64_##name, out(cs::name(v.p, v.n)))
#define WHOLE(name) X(name, out((long long)cs::name(v.x))) X(fp64_##name, out((long long)cs::name(v.p)))
#define PAIR(name, T, x, ...) [&] { T n = 0; const auto m = cs::name(x, __VA_ARGS__); return out(m, n); }()
#define COMPLEX(name) X(complex_##name, out(cs::name(C(v.x, v.y))))
#define DIRECT \
  ONE(ceil) ONE(floor) ONE(trunc) ONE(round) ONE(rint) ONE(nearbyint) ONE(sqrt) ONE(cbrt) ONE(exp) ONE(exp2) ONE(expm1) ONE(log) ONE(log2) ONE(log10) ONE(log1p) ONE(sin) \
  ONE(cos) ONE(tan) ONE(asin) ONE(acos) ONE(atan) ONE(sinh) ONE(cosh) ONE(tanh) ONE(asinh) ONE(acosh) ONE(atanh) ONE(erf) ONE(erfc) ONE(lgamma) ONE(tgamma) ONE(fabs) \
  TWO(pow) TWO(atan2) TWO(hypot) TWO(fmod) TWO(remainder) TWO(fdim) TWO(fmax) TWO(fmin) TWO(nextafter) TIMES(ldexp) TIMES(scalbn) TIMES(scalbln) \
  WHOLE(lround) WHOLE(llround) WHOLE(lrint) WHOLE(llrint) X(fma, out(cs::fma(v.x, v.y, v.z))) X(fp64_fma, out(cs::fma(v.p, v.q, v.r))) \
  X(frexp, PAIR(frexp, int, v.x, &n)) X(modf, PAIR(modf, float, v.x, &n)) X(remquo, PAIR(remquo, int, v.x, v.y, &n)) \
  X(fp64_frexp, PAIR(frexp, int, v.p, &n)) X(fp64_modf, PAIR(modf, double, v.p, &n)) X(fp64_remquo, PAIR(remquo, int, v.p, v.q, &n))
#ifdef CMATH_STAND_IN
#define FUNCTIONS DIRECT
#else
using C = cs::complex<float>;
__host__ __device__ inline Words out(C v) { return out(v.real(), v.imag()); }
#define FUNCTIONS DIRECT ONE(abs) ONE(logb) TWO(copysign) WHOLE(ilogb) \
  X(hypot3, out(cs::hypot(v.x, v.y, v.z))) X(lerp, out(cs::lerp(v.x, v.y, v.z))) X(fp64_hypot3, out(cs::hypot(v.p, v.q, v.r))) X(fp64_lerp, out(cs::lerp(v.p, v.q, v.r))) \
  COMPLEX(exp) COMPLEX(log) COMPLEX(log10) COMPLEX(sqrt) COMPLEX(sin) COMPLEX(cos) COMPLEX(tan) COMPLEX(sinh) COMPLEX(cosh) COMPLEX(tanh) COMPLEX(asin) COMPLEX(acos) \
  COMPLEX(atan) COMPLEX(asinh) COMPLEX(acosh) COMPLEX(atanh) COMPLEX(abs) COMPLEX(arg) COMPLEX(norm) COMPLEX(conj) COMPLEX(proj) \
  X(complex_polar, out(cs::polar(v.x, v.y))) X(complex_pow, out(cs::pow(C(v.x, v.y), C(v.z, v.w)))) \
  X(complex_times, out(C(v.x, v.y) * C(v.z, v.w))) X(complex_over, out(C(v.x, v.y) / C(v.z, v.w)))
#endif

#define X(name, value) \
  struct name##_kernel { __device__ void operator()(Words* p) const { const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const In v = input(i); p[i] = value; } };
FUNCTIONS
#undef X

constexpr uint32_t kThreads = 256, kBlocks = 256, kInputs = kThreads * kBlocks;

#ifdef CMATH_STAND_IN
struct Launcher {
  alignas(128) unsigned char memory[4096];  // no kernel here has shared memory
  template <class Kernel> void operator()(Kernel kernel, Words* p) { emu::shared_region(memory, sizeof memory); emu::run_grid(kBlocks, kThreads, 0, [=] { kernel(p); }); }
};
#else
struct Launcher {
  cuda::stream stream{cuda::devices[0]};
  template <class Kernel> void operator()(Kernel kernel, Words* p) { cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), kernel, p); stream.sync(); }
};
#endif

template <class Kernel> void run(Launcher& launch, const char* name, Kernel kernel, Words* p, const char* folder) {
  launch(kernel, p);
  std::vector<Words> v(kInputs);
  cudaMemcpy(v.data(), p, kInputs * sizeof(Words), cudaMemcpyDeviceToHost);
  const bool wide = !std::strncmp(name, "fp64_", 5);
  const auto nan = [&](uint32_t low, uint32_t high) { return wide ? ((uint64_t(high) << 32 | low) & 0x7FFFFFFFFFFFFFFFu) > 0x7FF0000000000000u : (low & 0x7FFFFFFFu) > 0x7F800000u; };
  uint64_t all = 14695981039346656037u, plain = all;
  const auto add = [](uint64_t& h, uint32_t w) { h = (h ^ w) * 1099511628211u, h ^= h >> 32; };
  for (uint32_t i = 0; i < kInputs; i++) {
    const Words& w = v[i];
    for (const uint32_t one : {w.a, w.b, w.c, w.d}) add(all, one);
    const In in = input(i);
    if (wide ? in.p != in.p || in.q != in.q || in.r != in.r : in.x != in.x || in.y != in.y || in.z != in.z || in.w != in.w) continue;
    if (wide) nan(w.a, w.b) ? add(plain, 1u) : (add(plain, w.a), add(plain, w.b));
    else for (const uint32_t one : {w.a, w.b}) add(plain, nan(one, 0u) ? 1u : one);
    add(plain, w.c), add(plain, w.d);
  }
  std::printf("%s %016llx %016llx\n", name, (unsigned long long)all, (unsigned long long)plain);
  if (folder)
    if (FILE* f = std::fopen((std::string(folder) + "/" + name).c_str(), "wb")) std::fwrite(v.data(), sizeof(Words), kInputs, f), std::fclose(f);
}

static_assert(cs::fabs(-2.0f) == 2.0f, "a constant expression stays one");

// The functions on the host have the values of the C library, as with nvcc.
template <class T> bool same(T a, T b) { return !std::memcmp(&a, &b, sizeof a) || (a != a && b != b); }
bool host_is_the_host() {
  bool good = true;
  for (uint32_t i = 4096; i < 8192; i++) {
    const In v = input(i);
    good = good && same(cs::exp(v.x), ::expf(v.x)) && same(cs::sin(v.x), ::sinf(v.x)) && same(cs::pow(v.x, v.y), ::powf(v.x, v.y)) && same(cs::exp(v.p), ::exp(v.p)) && same(cs::erf(v.x), ::erff(v.x));
  }
  return good;
}

int main(int argc, char** argv) {
  if (!host_is_the_host()) return std::fprintf(stderr, "a function on the host has not the value of the C library\n"), 1;
  Launcher launch;
  Words* p;
  if (cudaMalloc(&p, kInputs * sizeof(Words))) return 1;
  const char* const folder = argc > 1 ? argv[1] : nullptr;
#define X(name, value) run(launch, #name, name##_kernel{}, p, folder);
  FUNCTIONS
#undef X
  cudaFree(p);
}
