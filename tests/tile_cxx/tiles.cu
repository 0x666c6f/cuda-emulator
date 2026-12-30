// SPDX-License-Identifier: Apache-2.0
// Kernels of CUDA Tile C++, for a GB10 with nvcc --enable-tile and for the emulator (README.md).   tiles real|whole|casts|shapes OUT
#ifndef __CUDACC__
#include <cuda_builtins.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_tile.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace ct = cuda::tiles;
constexpr int kTile = 256, kBlocks = 16, kAll = kTile * kBlocks;
template <class T> using Line = ct::tile<T, ct::shape<kTile>>;
template <class T> __tile__ auto line(T* p) { return ct::partition_view(ct::tensor_span(p, ct::extents<unsigned, kAll>{}), ct::shape<kTile>{}); }

/* ---- launches ---- */

#ifdef __CUDACC__
void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(1);
}
template <class T> struct Gpu {
  T* p;
  size_t n;
  explicit Gpu(size_t n_) : n(n_) { ok(cudaMalloc(&p, n * sizeof(T))), ok(cudaMemset(p, 0xC3, n * sizeof(T))); }
  explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  Gpu(const Gpu&) = delete;
  ~Gpu() { ok(cudaFree(p)); }
  std::vector<unsigned char> back() { std::vector<unsigned char> v(n * sizeof(T)); ok(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost)); return v; }
};
#define LAUNCH(BLOCKS, KERNEL, ...) KERNEL<<<BLOCKS>>>(__VA_ARGS__), ok(cudaGetLastError()), ok(cudaDeviceSynchronize())
#else
template <class T> struct Gpu {
  std::vector<unsigned char> v;
  T* p;
  explicit Gpu(size_t n) : v(n * sizeof(T), 0xC3), p((T*)v.data()) {}
  explicit Gpu(const std::vector<T>& from) : Gpu(from.size()) { memcpy(v.data(), from.data(), v.size()); }
  Gpu(const Gpu&) = delete;
  std::vector<unsigned char> back() { return v; }
};
#define LAUNCH(BLOCKS, KERNEL, ...) emu::run_tiles(BLOCKS, [&] { KERNEL(__VA_ARGS__); })
#endif
FILE* out;
void group(const std::string& name, const std::vector<unsigned char>& bytes) {
  char head[64] = {};
  snprintf(head, sizeof head, "%s %zu", name.c_str(), bytes.size());
  if (fwrite(head, sizeof head, 1, out) != 1 || fwrite(bytes.data(), 1, bytes.size(), out) != bytes.size()) exit(5);
}

/* ---- drawn numbers ---- */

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
template <class T> constexpr int kMantissa = 0;
template <> constexpr int kMantissa<float> = 23;
template <> constexpr int kMantissa<double> = 52;
template <> constexpr int kMantissa<__half> = 10;
template <> constexpr int kMantissa<__nv_bfloat16> = 7;
template <class T> T with(uint64_t w) { T v; memcpy(&v, &w, sizeof v); return v; }
// `turn`: the special numbers of three vectors meet each other. `alone`: no NaN with payload beside another one, whose order tileiras picks.
template <class T> std::vector<T> numbers(Random& r, int turn) {
  std::vector<T> v(kAll);
  const int width = 8 * sizeof(T), m = kMantissa<T>;
  const uint64_t sign = 1ull << (width - 1), one = m ? 1ull << m : 1, inf = m ? (sign - 1) / one * one : sign - 1, unit = inf / 2 / one * one;
  const std::vector<uint64_t> special = m ? std::vector<uint64_t>{0, 1, one - 1, one, one + 1, unit - 1, unit, unit + 1, unit + one + one / 2, inf - 1, inf, inf + one / 2 + (turn == 0 ? 5 : 0)}
                                          : std::vector<uint64_t>{0, 1, 2, 3, 7, sign - 2, sign - 1, sign / 2, 5, 100, 127, 64};
  for (int i = 0; i < kAll; i++) {
    uint64_t w = r.next();
    const int n = i / (turn == 0 ? 1 : turn == 1 ? 24 : 7) % 24;
    if (i < 1152) w = special[n / 2] | (n % 2 ? sign : 0);
    else if (m) w = r.below(2) ? (w & (sign | (one - 1))) | (unit / one - 2 + r.below(5)) * one : w;
    else if (r.below(2)) w = r.below(300) - 150;
    if (m && turn && (w & (sign - 1)) > inf) w = unit;  // one NaN at a time
    if constexpr (std::is_same_v<T, bool>) v[i] = w >> 3 & 1; else v[i] = with<T>(w);
  }
  return v;
}
template <class T> std::vector<T> divisors(std::vector<T> v) {
  for (T& x : v) if (x == T(0) || x == T(-1)) x = T(3);
  return v;
}

/* ---- one function of three vectors ---- */

template <class F, class A, class B, class C, class R> __tile_global__ void each(const A* __restrict__ a, const B* __restrict__ b, const C* __restrict__ c, R* __restrict__ to) {
  const auto i = ct::bid().x;
  line(to).store(F::of(line(a).load(i), line(b).load(i), line(c).load(i)), i);
}
template <class F, class Out = void, class A, class B, class C> void run(const std::string& name, const std::vector<A>& a, const std::vector<B>& b, const std::vector<C>& c) {
  using R = std::conditional_t<std::is_void_v<Out>, A, Out>;
  Gpu<A> x(a);
  Gpu<B> y(b);
  Gpu<C> z(c);
  Gpu<R> to(kAll);
  LAUNCH(kBlocks, (each<F, A, B, C, R>), x.p, y.p, z.p, to.p);
  group(name, to.back());
}
#define F_(NAME, ...) struct NAME { template <class A, class B, class C> static __tile__ auto of(A a, B b, C c) { (void)a, (void)b, (void)c; return __VA_ARGS__; } }
F_(Plus, a + b); F_(Minus, a - b); F_(Times, a * b); F_(Over, a / b); F_(Fused, ct::fma(a, b, c));
F_(Larger, ct::max(a, b)); F_(Smaller, ct::min(a, b)); F_(LargerNan, ct::max(a, b, ct::propagate_nan_t{})); F_(SmallerNan, ct::min(a, b, ct::propagate_nan_t{}));
F_(Negative, -a); F_(Size, ct::abs(a)); F_(IsNan, ct::isnan(a)); F_(IsInf, ct::isinf(a));
F_(Less, a < b); F_(LessEqual, a <= b); F_(Greater, a > b); F_(GreaterEqual, a >= b); F_(Equal, a == b); F_(Unequal, a != b);
F_(Rest, a % b); F_(Up, ct::ceildiv(a, b)); F_(Down, ct::floordiv(a, b)); F_(High, ct::mulhi(a, b)); F_(Both, a & b); F_(Either, a | b); F_(One, a ^ b); F_(Not, ~a);
F_(Left, a << b); F_(Right, a >> b); F_(Promoted, +a); F_(AndAlso, a && b); F_(OrElse, a || b); F_(NotAt, !a); F_(Picked, ct::select(c, a, b));
F_(BesideNumber, ct::max((a + 3) / 2, 1 - a));
template <class M> struct By {
  F_(Plus, ct::add(a, b, M{})); F_(Minus, ct::sub(a, b, M{})); F_(Times, ct::mul(a, b, M{})); F_(Over, ct::div(a, b, M{})); F_(Fused, ct::fma(a, b, c, M{}));
};
template <class M> struct Flushed {
  using Z = ct::round_subnormals_to_zero_t;
  F_(Plus, ct::add(a, b, M{}, Z{})); F_(Minus, ct::sub(a, b, M{}, Z{})); F_(Times, ct::mul(a, b, M{}, Z{})); F_(Over, ct::div(a, b, M{}, Z{})); F_(Fused, ct::fma(a, b, c, M{}, Z{}));
};
F_(LargerZero, ct::max(a, b, ct::suppress_nan_t{}, ct::round_subnormals_to_zero_t{})); F_(SmallerZero, ct::min(a, b, ct::propagate_nan_t{}, ct::round_subnormals_to_zero_t{}));

template <class T, template <class> class How, class M> void five(const std::string& name, const std::vector<T>& a, const std::vector<T>& b, const std::vector<T>& c) {
  run<typename How<M>::Plus>(name + "/add", a, b, c), run<typename How<M>::Minus>(name + "/sub", a, b, c), run<typename How<M>::Times>(name + "/mul", a, b, c);
  run<typename How<M>::Over>(name + "/div", a, b, c), run<typename How<M>::Fused>(name + "/fma", a, b, c);
}
template <class T> void real(const std::string& name) {
  Random r{sizeof(T) + kMantissa<T>};
  std::vector<T> a = numbers<T>(r, 0), b = numbers<T>(r, 1), c = numbers<T>(r, 2);
  if constexpr (std::is_same_v<T, float>)
    for (int i = 3000; i < 3200; i++) {  // quotients and products beside the smallest normal number, and just below it before they are rounded
      const uint32_t low = i % 3 ? 0x7FFFFFu - i % 5 : r.below(1 << 23), e = 1 + r.below(100);
      a[i] = with<T>(uint64_t(i % 2) << 31 | (e + i / 2 % 2) << 23 | low), b[i] = i < 3100 ? with<T>((e + 127) << 23 | i % 7 / 3) : b[i];
      if (i >= 3100) b[i] = with<T>((128 - (e + i / 2 % 2) - i % 2 + (e < 2 ? 0 : 0)) << 23 | i % 4), c[i] = T(0);
    }
  run<Plus>(name + "/+", a, b, c), run<Minus>(name + "/-", a, b, c), run<Times>(name + "/*", a, b, c), run<Over>(name + "//", a, b, c), run<Fused>(name + "/fma", a, b, c);
  five<T, By, ct::round_ties_to_even_t>(name + "/rn", a, b, c), five<T, By, ct::round_toward_zero_t>(name + "/rz", a, b, c);
  five<T, By, ct::round_toward_negative_t>(name + "/rd", a, b, c), five<T, By, ct::round_toward_positive_t>(name + "/ru", a, b, c);
  if constexpr (std::is_same_v<T, float>) {
    five<T, Flushed, ct::round_ties_to_even_t>(name + "/ftz_rn", a, b, c), five<T, Flushed, ct::round_toward_zero_t>(name + "/ftz_rz", a, b, c);
    five<T, Flushed, ct::round_toward_negative_t>(name + "/ftz_rd", a, b, c), five<T, Flushed, ct::round_toward_positive_t>(name + "/ftz_ru", a, b, c);
    run<LargerZero>(name + "/max_ftz", a, b, c), run<SmallerZero>(name + "/min_nan_ftz", a, b, c);
  }
  run<Larger>(name + "/max", a, b, c), run<Smaller>(name + "/min", a, b, c), run<LargerNan>(name + "/max_nan", a, b, c), run<SmallerNan>(name + "/min_nan", a, b, c);
  run<Negative>(name + "/neg", a, b, c), run<Size>(name + "/abs", a, b, c), run<IsNan, bool>(name + "/isnan", a, b, c), run<IsInf, bool>(name + "/isinf", a, b, c), run<BesideNumber>(name + "/numbers", b, b, c);
  run<Less, bool>(name + "/<", a, b, c), run<LessEqual, bool>(name + "/<=", a, b, c), run<Greater, bool>(name + "/>", a, b, c), run<GreaterEqual, bool>(name + "/>=", a, b, c), run<Equal, bool>(name + "/==", a, b, c), run<Unequal, bool>(name + "/!=", a, b, c);
}
template <class T> void whole(const std::string& name) {
  Random r{sizeof(T) * 2 + std::is_signed_v<T>};
  const std::vector<T> a = numbers<T>(r, 0), b = numbers<T>(r, 1), d = divisors(b);
  std::vector<T> by = b;
  for (T& x : by) x = T(unsigned(x) % (8 * sizeof(T)));
  std::vector<char> which(kAll);
  for (char& x : which) x = r.below(3);
  run<Plus>(name + "/+", a, b, a), run<Minus>(name + "/-", a, b, a), run<Times>(name + "/*", a, b, a), run<Over>(name + "//", a, d, a), run<Rest>(name + "/%", a, d, a), run<Up>(name + "/ceildiv", a, d, a);
  run<Down>(name + "/floordiv", a, d, a), run<High>(name + "/mulhi", a, b, a), run<Larger>(name + "/max", a, b, a), run<Smaller>(name + "/min", a, b, a), run<Both>(name + "/&", a, b, a), run<Either>(name + "/|", a, b, a);
  run<One>(name + "/^", a, b, a), run<Not>(name + "/~", a, b, a), run<Left>(name + "/<<", a, by, a), run<Right>(name + "/>>", a, by, a), run<Negative>(name + "/neg", a, b, a), run<Promoted, decltype(+T())>(name + "/promoted", a, b, a);
  if constexpr (std::is_signed_v<T>) run<Size>(name + "/abs", a, b, a);
  run<Less, bool>(name + "/<", a, b, a), run<LessEqual, bool>(name + "/<=", a, b, a), run<Greater, bool>(name + "/>", a, b, a), run<GreaterEqual, bool>(name + "/>=", a, b, a), run<Equal, bool>(name + "/==", a, b, a), run<Unequal, bool>(name + "/!=", a, b, a);
  run<AndAlso, bool>(name + "/&&", a, b, a), run<OrElse, bool>(name + "/||", a, b, a), run<NotAt, bool>(name + "/!", a, b, a), run<Picked>(name + "/select", a, b, which);
}

/* ---- conversions ---- */

template <class T> struct To { F_(Cast, ct::element_cast<T>(a)); };
template <class T, class M> struct ToBy { F_(Cast, ct::element_cast<T>(a, M{})); };
#define TYPES(X) X(int8_t) X(uint8_t) X(int16_t) X(uint16_t) X(int32_t) X(uint32_t) X(int64_t) X(uint64_t) X(__half) X(__nv_bfloat16) X(float) X(double)
template <class A> void casts(const std::string& name) {
  Random r{99 + sizeof(A)};
  const std::vector<A> a = numbers<A>(r, 0);
#define X(T) run<typename To<T>::Cast, T>(name + " to " #T, a, a, a);
  TYPES(X)
#undef X
  run<typename To<bool>::Cast, bool>(name + " to bool", a, a, a);
  if constexpr (std::is_same_v<A, double>) {
    run<typename ToBy<float, ct::round_toward_zero_t>::Cast, float>(name + " to float rz", a, a, a), run<typename ToBy<float, ct::round_toward_negative_t>::Cast, float>(name + " to float rd", a, a, a);
    run<typename ToBy<float, ct::round_toward_positive_t>::Cast, float>(name + " to float ru", a, a, a);
  }
  if constexpr (kMantissa<A> > 20) run<typename ToBy<__half, ct::round_toward_zero_t>::Cast, __half>(name + " to __half rz", a, a, a), run<typename ToBy<__nv_bfloat16, ct::round_toward_zero_t>::Cast, __nv_bfloat16>(name + " to __nv_bfloat16 rz", a, a, a);
}
template <class A> void flags(const std::vector<bool>& from) {
  std::vector<unsigned char> bytes(from.begin(), from.end());
  Gpu<unsigned char> x(bytes);
  Gpu<A> to(kAll);
  LAUNCH(kBlocks, (each<typename To<A>::Cast, bool, bool, bool, A>), (const bool*)x.p, (const bool*)x.p, (const bool*)x.p, to.p);
  group("bool to " + std::to_string(sizeof(A)) + (kMantissa<A> ? "f" : "i") + std::to_string(kMantissa<A>), to.back());
}

/* ---- shapes, reductions and views of whole numbers ---- */

using S3 = ct::shape<4, 8, 2>;
using Box = ct::tile<int, S3>;
template <class T, class V> __tile__ void put(int* to, int& at, V v) {  // the elements one after the other
  constexpr unsigned n = ct::tile_size_v<V>;
  ct::partition_view(ct::tensor_span(to + at, ct::extents<unsigned, n>{}), ct::shape<n>{}).store(ct::reshape<ct::shape<n>>(ct::element_cast<int>(v)), 0);
  at += n;
}
#define PUT(...) put<int>(to, at, __VA_ARGS__)
__tile_global__ void shapes(const int* __restrict__ from, int* __restrict__ to) {
  using namespace ct::literals;
  int at = 0;
  const auto cube = ct::tensor_span(from, ct::extents<unsigned, 4, 8, 2>{});
  const Box x = ct::partition_view(cube, S3{}).load(0, 0, 0);
  PUT(ct::transpose(x)), PUT(ct::reshape<ct::shape<2, 32>>(x)), PUT(ct::broadcast<ct::shape<2, 4, 8, 2>>(x));
  PUT(ct::cat<0>(x, x + 1)), PUT(ct::cat<1>(x, x + 1)), PUT(ct::cat(x, x + 1, 2_ic));
  PUT(ct::extract(x, ct::shape<2, 2, 1>{}, 1, 3, 0)), PUT(ct::extract(x, ct::shape<4, 1, 2>{}, 0, 5, 0));
  PUT(ct::insert(x, ct::full<ct::tile<int, ct::shape<2, 4, 1>>>(-7), 1, 1, 1));
  PUT(ct::iota<Box>()), PUT(ct::ones<Box>() + ct::zeros<Box>()), PUT(ct::tile{{1, 2, 3, 4}}), PUT(ct::tile{{{1, 2}, {3, 4}}});
  PUT(ct::reduce_max<0>(x)), PUT(ct::reduce_max<1>(x)), PUT(ct::reduce_max(x, 2_ic)), PUT(ct::reduce_min<0>(x)), PUT(ct::reduce_min<1>(x)), PUT(ct::sum<0>(x)), PUT(ct::sum<1>(x)), PUT(ct::sum<2>(x)), PUT(ct::prod<1>(x));
  PUT(ct::reduce_bitand<1>(x)), PUT(ct::reduce_bitor<0>(x)), PUT(ct::reduce_bitxor<2>(x)), PUT(ct::all_of<2>(x)), PUT(ct::any_of<1>(x > 100));
  PUT(x + ct::extract(x, ct::shape<4, 1, 2>{}, 0, 0, 0)), PUT(x * ct::reshape<ct::shape<8, 1>>(ct::iota<ct::tile<int, ct::shape<8>>>())), PUT(ct::extract(x, ct::shape<1, 8, 1>{}, 0, 0, 0) - ct::extract(x, ct::shape<4, 1, 2>{}, 0, 0, 0));
  PUT(5 - x), PUT(x << 3), PUT(x % 7 == ct::zeros<ct::tile<int, ct::shape<1>>>());
  // Views: parts of tensors, over their ends too, by rows, by columns and with strides.
  const auto plane = ct::tensor_span(from, ct::extents(13u, 21u));
  const auto cut = ct::partition_view(plane, ct::shape<4, 8>{});
  for (int i = 0; i < 4; i++) PUT(cut.load_masked(i, 2)), PUT(cut.load_masked(ct::view_padding_zero_t{}, i, -1));
  PUT(cut.load(2, 1));
  PUT(ct::partition_view(ct::tensor_span(from, ct::extents(8u, 16u), ct::layout_left{}), ct::shape<4, 8>{}).load(1, 1));
  using Steps = ct::strides<unsigned, 40, 2>;
  PUT(ct::partition_view(ct::tensor_span(from, typename ct::layout_strided<Steps>::template mapping<ct::extents<unsigned, 8, 16>>(ct::extents<unsigned, 8, 16>{}, Steps{})), ct::shape<4, 8>{}).load(1, 0));
  PUT(ct::partition_view(ct::tensor_span(from + 3, ct::extents(4_ic, 16_ic)), ct::shape<2, 8>{}).load(1, 1));
  const auto pointers = from + ct::iota<ct::tile<int, ct::shape<16>>>() * 5;
  PUT(ct::load(pointers)), PUT(ct::load_masked(pointers, ct::iota<ct::tile<int, ct::shape<16>>>() % 3 == 0, -9)), PUT((pointers + 4) - pointers), PUT(pointers == nullptr);
  const auto target = ct::partition_view(ct::tensor_span(to + at, ct::extents(6u, 20u)), ct::shape<4, 8>{});
  const auto part = ct::extract(ct::reshape<ct::shape<4, 16>>(x), ct::shape<4, 8>{}, 0, 1);
  target.store(part, 0, 0), target.store_masked(part + 1000, 1, 2), at += 120;
  ct::store(to + at + ct::iota<ct::tile<int, ct::shape<8>>>() * 3, ct::iota<ct::tile<int, ct::shape<8>>>());
  ct::store_masked(to + at + 1 + ct::iota<ct::tile<int, ct::shape<8>>>() * 3, ct::iota<ct::tile<int, ct::shape<8>>>() + 50, ct::iota<ct::tile<int, ct::shape<8>>>() > 4);
}
template <class T, ct::view_padding P> __tile_global__ void padded(const T* __restrict__ from, T* __restrict__ to) {
  const auto cut = ct::partition_view(ct::tensor_span(from, ct::extents(kTile - 60u)), ct::shape<64>{});
  const auto put = ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 128>{}), ct::shape<64>{});
  put.store(cut.template load_masked<P>(3), 0), put.store(cut.load_masked(ct::view_padding_constant<P>{}, 9), 1);
}
__tile_global__ void places(unsigned* to) {
  const auto b = ct::bid();
  const auto n = ct::num_blocks();
  const auto one = [](unsigned v) { return ct::full<ct::tile<unsigned, ct::shape<1>>>(v); };
  const auto t = ct::cat<0>(ct::cat<0>(ct::cat<0>(one(b.x), one(b.y)), ct::cat<0>(one(b.z), one(n.x))), ct::cat<0>(ct::cat<0>(one(n.y), one(n.z)), ct::cat<0>(one(7), one(8))));
  ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 24 * 8>{}), ct::shape<8>{}).store(t, b.x + 4 * b.y + 12 * b.z);
}
template <class T, ct::view_padding... P> void paddings(const std::string& name) {
  Random r{7};
  Gpu<T> from(numbers<T>(r, 0));
  int n = 0;
  (([&] {
     Gpu<T> to(128);
     LAUNCH(1, (padded<T, P>), from.p, to.p);
     group("padding " + name + " " + std::to_string(n++), to.back());
   }()), ...);
}

int main(int argc, char** argv) {
  if (argc != 3 || !(out = fopen(argv[2], "wb"))) return 2;
#ifndef __CUDACC__
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  const std::string part = argv[1];
  // The emulator compiles one part at a time.
#if !defined(PART) || PART == 0
  if (part == "real") return real<float>("f32"), real<double>("f64"), real<__half>("f16"), real<__nv_bfloat16>("bf16"), fclose(out) ? 5 : 0;
#endif
#if !defined(PART) || PART == 1
  if (part == "whole") {
#define X(T) if constexpr (kMantissa<T> == 0) whole<T>(#T);
    X(int8_t) X(uint8_t) X(int16_t) X(uint16_t) X(int32_t) X(uint32_t) X(int64_t) X(uint64_t)
#undef X
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 2
  if (part == "casts") {
#define X(T) casts<T>(#T);
    TYPES(X)
#undef X
    std::vector<bool> b(kAll);
    for (int i = 0; i < kAll; i++) b[i] = i * 7 / 3 & 1;
#define X(T) flags<T>(b);
    TYPES(X)
#undef X
    return fclose(out) ? 5 : 0;
  }
#endif
#if !defined(PART) || PART == 3
  if (part == "shapes") {
    std::vector<int> v(2048);
    Random r{3};
    for (int& x : v) x = int(r.below(400)) - 100;
    Gpu<int> from(v), to(4096);
    LAUNCH(1, shapes, from.p, to.p);
    group("shapes", to.back());
    Gpu<unsigned> where(24 * 8);
    LAUNCH(dim3(4, 3, 2), places, where.p);
    group("bid", where.back());
    using enum ct::view_padding;
    paddings<float, zero, negative_zero, positive_inf, negative_inf, nan>("f32"), paddings<double, zero, negative_zero, positive_inf, negative_inf, nan>("f64");
    paddings<__half, zero, negative_zero, positive_inf, negative_inf, nan>("f16"), paddings<__nv_bfloat16, zero, negative_zero, positive_inf, negative_inf, nan>("bf16"), paddings<int64_t, zero>("s64");
    return fclose(out) ? 5 : 0;
  }
#endif
  return 3;
}
