// SPDX-License-Identifier: Apache-2.0
// CUB and Thrust over drawn input: the same source for nvcc on a GB10 and for the emulator. Each case gives a line, its name and a digest of all its output.
// -DCCCL_PART=0 to 12 has the cases of one program. README.md has the commands
#include <cub/cub.cuh>
#if CCCL_PART == 10
#include <cuda/barrier>
#include <cuda/warp>
#include <cuda/std/complex>
#endif
#include <cub/device/device_segmented_scan.cuh>
#include <cub/block/block_shuffle.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/unique.h>
#include <thrust/set_operations.h>
#include <cuda_runtime.h>
#include <thrust/binary_search.h>
#include <thrust/partition.h>
#include <thrust/extrema.h>
#include <thrust/merge.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/adjacent_difference.h>
#include <thrust/transform.h>
#include <thrust/for_each.h>
#include <thrust/tabulate.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/permutation_iterator.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifdef CUDA_EMU_NVCC
#include "device_math.h"  // the GB10's own functions, behind all headers of CCCL
#endif

struct Random {
  uint64_t s;
  uint32_t next() { s = s * 6364136223846793005u + 1442695040888963407u; uint32_t x = uint32_t((s >> 18 ^ s) >> 27), r = s >> 59; return x >> r | x << (-r & 31); }
};
template <class T> T draw(Random& r) {
  if constexpr (std::is_floating_point_v<T>) { float x = float(int(r.next() >> 8) - (1 << 23)) * 0x1p-20f; int e = int(r.next() % 9) - 4; return T(ldexpf(x, e)); }
  else { uint64_t hi = r.next(), lo = r.next(); return T(hi << 32 | lo); }
}
template <class T> struct Device {
  T* p; size_t n; Device(size_t n) : n(n) { cudaMalloc(&p, n * sizeof(T) + 64); cudaMemset(p, 0, n * sizeof(T)); }
  Device(const std::vector<T>& v) : Device(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); } ~Device() { cudaFree(p); }
  std::vector<T> host() const { std::vector<T> v(n); cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};
inline uint64_t add(uint64_t h, const void* p, size_t n) {
  for (size_t i = 0; i < n; i++) h = (h ^ ((const unsigned char*)p)[i]) * 1099511628211u; return h;
}
template <class... V> void line(const std::string& name, const V&... v) {
  uint64_t h = 14695981039346656037u; ((h = add(h, v.data(), v.size() * sizeof(v[0]))), ...);
  printf("%s %016llx\n", name.c_str(), (unsigned long long)h); fflush(stdout);
}
template <class F> void two(F f) {
  size_t b = 0; cudaError_t e = f(nullptr, b); void* t; cudaMalloc(&t, b + 1); if (!e) e = f(t, b); cudaDeviceSynchronize();
  if (e) printf("error %d\n", int(e)); cudaFree(t);
}
static const int kSizes[] = {0, 1, 37, 4096, 70001};
template <class T> const char* name_of() {
  return std::is_same_v<T, float> ? "float" : std::is_same_v<T, double> ? "double" : std::is_same_v<T, uint8_t> ? "u8" : std::is_same_v<T, int16_t> ? "s16" : std::is_same_v<T, int> ? "int" : "u64";
}
template <class T> std::vector<T> drawn(Random& r, int n) { std::vector<T> v(n); for (auto& x : v) x = draw<T>(r); return v; }
template <class T, class F> void sizes(const char* what, F f) {
  for (int n : kSizes) { Random r{uint64_t(n + 11)}; f(r, n, std::string(what) + " " + name_of<T>() + " " + std::to_string(n)); }
}
struct Less { template <class T> __host__ __device__ bool operator()(const T& a, const T& b) const { return a < b; } };
struct Small { template <class T> __host__ __device__ bool operator()(const T& a) const { return a < T(100); } };
struct Large { template <class T> __host__ __device__ bool operator()(const T& a) const { return a > T(5); } };
struct Far {
  template <class T> __host__ __device__ bool operator()(const T& a, const T& b) const { return (uint64_t(a) >> 3) == (uint64_t(b) >> 3); }
};
template <class T> struct Twice { __host__ __device__ T operator()(T a) const { return T(a + a); } };
// one rounding: nvcc would join a product and a sum, and g++ here does not
struct Triple {
  __host__ __device__ float operator()(float a, float b, float c) const { return __builtin_fmaf(a, b, c); }
};
struct Curve { __host__ __device__ float operator()(float x) const { return fmaf(sinf(x), expf(-x * x), rsqrtf(fabsf(x) + 1)); } };
struct Mix { int* p; __host__ __device__ void operator()(int i) const { p[i] ^= i * 77; } };
struct Place { int n; __host__ __device__ int operator()(int i) const { return int(uint64_t(i) * 7919 % uint64_t(n ? n : 1)); } };

template <class T> void sorts() {
  sizes<T>("radix keys", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); two([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortKeys(t, b, a.p, o.p, n); });
    line(name, o.host());
  });
  sizes<T>("radix pairs down", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); Device<int> v(drawn<int>(r, n)), w(n);
    two([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairsDescending(t, b, a.p, o.p, v.p, w.p, n); }); line(name, o.host(), w.host());
  });
  sizes<T>("merge pairs", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)); Device<int> v(drawn<int>(r, n));
    two([&](void* t, size_t& b) { return cub::DeviceMergeSort::StableSortPairs(t, b, a.p, v.p, n, Less()); }); line(name, a.host(), v.host());
  });
}
template <class T> void reductions() {
  sizes<T>("sum", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(1); two([&](void* t, size_t& b) { return cub::DeviceReduce::Sum(t, b, a.p, o.p, n); }); line(name, o.host());
  });
  sizes<T>("min max", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(1), p(1); two([&](void* t, size_t& b) { return cub::DeviceReduce::Min(t, b, a.p, o.p, n); });
    two([&](void* t, size_t& b) { return cub::DeviceReduce::Max(t, b, a.p, p.p, n); }); line(name, o.host(), p.host());
  });
  sizes<T>("arg max", [](Random& r, int n, auto name) {
    if (!n) return; Device<T> a(drawn<T>(r, n)), o(1); Device<int> i(1);
    two([&](void* t, size_t& b) { return cub::DeviceReduce::ArgMax(t, b, a.p, o.p, i.p, n); }); line(name, o.host(), i.host());
  });
  sizes<T>("by key", [](Random& r, int n, auto name) {
    std::vector<int> k(n); for (int i = 0, c = 0; i < n; i++) k[i] = c += r.next() % 9 == 0; Device<int> dk(k), uk(n), c(1);
    Device<T> a(drawn<T>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceReduce::ReduceByKey(t, b, dk.p, uk.p, a.p, o.p, c.p, cuda::std::plus<>{}, n); });
    line(name, uk.host(), o.host(), c.host());
  });
  sizes<T>("segments", [](Random& r, int n, auto name) {
    std::vector<int> at{0}; while (at.back() < n) at.push_back(std::min<int>(n, at.back() + r.next() % 700)); Device<int> d(at);
    Device<T> a(drawn<T>(r, n)), o(at.size()); const int m = int(at.size()) - 1;
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedReduce::Sum(t, b, a.p, o.p, m, d.p, d.p + 1); }); line(name, o.host());
  });
}
template <class T> void scans() {
  sizes<T>("inclusive", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); two([&](void* t, size_t& b) { return cub::DeviceScan::InclusiveSum(t, b, a.p, o.p, n); });
    line(name, o.host());
  });
  sizes<T>("exclusive max", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveScan(t, b, a.p, o.p, cuda::maximum<>{}, T(3), n); }); line(name, o.host());
  });
  sizes<T>("exclusive by key", [](Random& r, int n, auto name) {
    std::vector<int> k(n); for (int i = 0, c = 0; i < n; i++) k[i] = c += r.next() % 90 == 0; Device<int> dk(k); Device<T> a(drawn<T>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSumByKey(t, b, dk.p, a.p, o.p, n); }); line(name, o.host());
  });
}
template <class T> void choices() {
  sizes<T>("select", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); Device<int> c(1);
    two([&](void* t, size_t& b) { return cub::DeviceSelect::If(t, b, a.p, o.p, c.p, n, Small()); }); auto h = o.host(); h.resize(c.host()[0]);
    line(name, h, c.host());
  });
  sizes<T>("flagged", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); std::vector<char> f(n); for (auto& x : f) x = r.next() % 3 == 0; Device<char> d(f); Device<int> c(1);
    two([&](void* t, size_t& b) { return cub::DeviceSelect::Flagged(t, b, a.p, d.p, o.p, c.p, n); }); auto h = o.host(); h.resize(c.host()[0]);
    line(name, h, c.host());
  });
  sizes<T>("unique", [](Random& r, int n, auto name) {
    auto v = drawn<T>(r, n); for (int i = 1; i < n; i++) if (r.next() % 2) v[i] = v[i - 1]; Device<T> a(v), o(n); Device<int> c(1);
    two([&](void* t, size_t& b) { return cub::DeviceSelect::Unique(t, b, a.p, o.p, c.p, n); }); auto h = o.host(); h.resize(c.host()[0]);
    line(name, h, c.host());
  });
  sizes<T>("partition", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), o(n); Device<int> c(1);
    two([&](void* t, size_t& b) { return cub::DevicePartition::If(t, b, a.p, o.p, c.p, n, Small()); }); line(name, o.host(), c.host());
  });
  sizes<T>("runs", [](Random& r, int n, auto name) {
    auto v = drawn<T>(r, n); for (int i = 1; i < n; i++) if (r.next() % 4) v[i] = v[i - 1]; Device<T> a(v), o(n); Device<int> l(n), c(1);
    two([&](void* t, size_t& b) { return cub::DeviceRunLengthEncode::Encode(t, b, a.p, o.p, l.p, c.p, n); }); auto h = o.host(); auto m = l.host();
    h.resize(c.host()[0]); m.resize(h.size()); line(name, h, m, c.host());
  });
}
void others() {
  sizes<uint8_t>("histogram", [](Random& r, int n, auto name) {
    Device<uint8_t> a(drawn<uint8_t>(r, n)); Device<int> h(256);
    two([&](void* t, size_t& b) { return cub::DeviceHistogram::HistogramEven(t, b, a.p, h.p, 257, 0, 256, n); }); line(name, h.host());
  });
  sizes<float>("histogram ranges", [](Random& r, int n, auto name) {
    Device<float> a(drawn<float>(r, n)), l(std::vector<float>{-8, -3.5f, -1, 0, 0.25f, 2, 9}); Device<int> h(6);
    two([&](void* t, size_t& b) { return cub::DeviceHistogram::HistogramRange(t, b, a.p, h.p, 7, l.p, n); }); line(name, h.host());
  });
  sizes<int>("differences", [](Random& r, int n, auto name) {
    Device<int> a(drawn<int>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceAdjacentDifference::SubtractLeftCopy(t, b, a.p, o.p, n); }); line(name, o.host());
  });
  sizes<float>("transform", [](Random& r, int n, auto name) {
    Device<float> a(drawn<float>(r, n)), c(drawn<float>(r, n)), d(drawn<float>(r, n)), o(n);
    if (cub::DeviceTransform::Transform(cuda::std::make_tuple(a.p, c.p, d.p), o.p, n, Triple())) exit(4); cudaDeviceSynchronize();
    line(name, o.host());
  });
  sizes<int>("for", [](Random& r, int n, auto name) {
    Device<int> a(drawn<int>(r, n)); int* p = a.p; if (cub::DeviceFor::Bulk(n, Mix{p})) exit(4); cudaDeviceSynchronize(); line(name, a.host());
  });
  sizes<int>("segmented sort", [](Random& r, int n, auto name) {
    std::vector<int> at{0}; while (at.back() < n) at.push_back(std::min<int>(n, at.back() + r.next() % 900));
    Device<int> d(at), a(drawn<int>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedSort::SortKeys(t, b, a.p, o.p, n, int(at.size()) - 1, d.p, d.p + 1); });
    line(name, o.host());
  });
}
template <class T> std::vector<T> host(const thrust::device_vector<T>& v) {
  std::vector<T> h(v.size()); thrust::copy(v.begin(), v.end(), h.begin()); return h;
}
template <class T> void with_thrust() {
  typedef thrust::device_vector<T> V;
  sizes<T>("thrust sort", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end()), b = a; thrust::sort(a.begin(), a.end());
    thrust::stable_sort(b.begin(), b.end(), thrust::greater<T>()); line(name, host(a), host(b));
  });
  sizes<T>("thrust sort by key", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end()); thrust::device_vector<int> v(n); thrust::sequence(v.begin(), v.end());
    thrust::sort_by_key(a.begin(), a.end(), v.begin()); line(name, host(a), host(v));
  });
  sizes<T>("thrust reduce", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end());
    std::vector<T> o{thrust::reduce(a.begin(), a.end()), thrust::transform_reduce(a.begin(), a.end(), Twice<T>(), T(1), thrust::plus<T>())};
    std::vector<long> c{thrust::count_if(a.begin(), a.end(), Small())}; line(name, o, c);
  });
  sizes<T>("thrust scan", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end()), b(n), c(n); thrust::inclusive_scan(a.begin(), a.end(), b.begin(), thrust::minimum<T>());
    thrust::exclusive_scan(a.begin(), a.end(), c.begin(), T(5), thrust::maximum<T>()); line(name, host(b), host(c));
  });
  sizes<T>("thrust choices", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end()), b(n), c = a; b.resize(thrust::copy_if(a.begin(), a.end(), b.begin(), Small()) - b.begin());
    thrust::stable_partition(c.begin(), c.end(), Small()); thrust::sort(a.begin(), a.end()); a.erase(thrust::unique(a.begin(), a.end()), a.end());
    line(name, host(a), host(b), host(c));
  });
  sizes<T>("thrust sets", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n), y = drawn<T>(r, n / 2); for (int i = 0; i < n / 4; i++) y[i] = x[i];
    V a(x.begin(), x.end()), b(y.begin(), y.end()), u(n + n / 2), d(n); thrust::sort(a.begin(), a.end()); thrust::sort(b.begin(), b.end());
    u.resize(thrust::set_union(a.begin(), a.end(), b.begin(), b.end(), u.begin()) - u.begin());
    d.resize(thrust::set_difference(a.begin(), a.end(), b.begin(), b.end(), d.begin()) - d.begin()); thrust::device_vector<int> at(b.size());
    thrust::lower_bound(a.begin(), a.end(), b.begin(), b.end(), at.begin()); line(name, host(u), host(d), host(at));
  });
  sizes<T>("thrust places", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); V a(x.begin(), x.end()), g(n); thrust::device_vector<int> m(n); thrust::tabulate(m.begin(), m.end(), Place{n});
    thrust::gather(m.begin(), m.end(), a.begin(), g.begin()); std::vector<long> w;
    if (n) { auto p = thrust::minmax_element(a.begin(), a.end()); w = {p.first - a.begin(), p.second - a.begin()}; } line(name, host(g), w);
  });
}
std::vector<int> bounds(Random& r, int n, int most) {
  std::vector<int> at{0}; while (at.back() < n) at.push_back(std::min<int>(n, at.back() + r.next() % most)); return at;
}
// Their kernels copy in bulk into `__shared__` variables, or take small and large pieces by turns
template <class T> void pieces() {
  sizes<T>("merge", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n), y = drawn<T>(r, n / 3); std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
    Device<T> a(x), c(y), o(n + n / 3); Device<int> u(drawn<int>(r, n)), v(drawn<int>(r, n / 3)), w(n + n / 3);
    two([&](void* t, size_t& b) { return cub::DeviceMerge::MergeKeys(t, b, a.p, n, c.p, n / 3, o.p); }); line(name, o.host());
    two([&](void* t, size_t& b) { return cub::DeviceMerge::MergePairs(t, b, a.p, u.p, n, c.p, v.p, n / 3, o.p, w.p); }); line(name + " pairs", o.host(), w.host());
  });
  sizes<T>("top", [](Random& r, int n, auto name) {
    const int k = n < 100 ? n : 99; if (!n) return;
    const auto any = cuda::execution::require(cuda::execution::determinism::not_guaranteed, cuda::execution::output_ordering::unsorted);
    Device<T> a(drawn<T>(r, n)), o(k), q(k);
    two([&](void* t, size_t& b) { return cub::DeviceTopK::MaxKeys(t, b, a.p, o.p, n, k, any); }); two([&](void* t, size_t& b) { return cub::DeviceTopK::MinKeys(t, b, a.p, q.p, n, k, any); });
    auto x = o.host(), y = q.host(); std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); line(name, x, y);  // CUB promises no order
  });
  sizes<T>("batches", [](Random& r, int n, auto name) {
    const auto at = bounds(r, n, 3000); const int m = int(at.size()) - 1; Device<T> a(drawn<T>(r, n)), o(n);
    std::vector<const void*> from(m); std::vector<void*> to(m); std::vector<int> bytes(m);
    for (int i = 0; i < m; i++) from[i] = a.p + at[i], to[i] = o.p + (n - at[i + 1]), bytes[i] = int(sizeof(T)) * (at[i + 1] - at[i]);
    Device<const void*> f(from); Device<void*> d(to); Device<int> l(bytes);
    two([&](void* t, size_t& b) { return cub::DeviceMemcpy::Batched(t, b, f.p, d.p, l.p, m); }); line(name, o.host());
  });
  sizes<T>("find", [](Random& r, int n, auto name) {
    auto x = drawn<T>(r, n); std::sort(x.begin(), x.end()); Device<T> a(x), v(drawn<T>(r, 500)); Device<int> o(500), q(1);
    two([&](void* t, size_t& b) { return cub::DeviceFind::LowerBound(t, b, a.p, n, v.p, 500, o.p, Less()); });
    two([&](void* t, size_t& b) { return cub::DeviceFind::FindIf(t, b, a.p, q.p, Large(), n); }); line(name, o.host(), q.host());
  });
}
void curve() {
  sizes<float>("curve", [](Random& r, int n, auto name) {
    Device<float> a(drawn<float>(r, n)), o(n); two([&](void* t, size_t& b) { b = 1; return t ? cub::DeviceTransform::Transform(a.p, o.p, n, Curve()) : cudaSuccess; });
    line(name, o.host());
  });
}
template <class T> void segments() {
  sizes<T>("segmented radix", [](Random& r, int n, auto name) {
    const auto at = bounds(r, n, 900); const int m = int(at.size()) - 1; Device<int> d(at), v(drawn<int>(r, n)), w(n); Device<T> a(drawn<T>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedRadixSort::SortKeys(t, b, a.p, o.p, n, m, d.p, d.p + 1); }); line(name, o.host());
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedRadixSort::SortPairsDescending(t, b, a.p, o.p, v.p, w.p, n, m, d.p, d.p + 1); }); line(name + " pairs", o.host(), w.host());
  });
  sizes<T>("segmented scan", [](Random& r, int n, auto name) {
    const auto at = bounds(r, n, 900); const int m = int(at.size()) - 1; Device<int> d(at); Device<T> a(drawn<T>(r, n)), o(n);
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedScan::InclusiveSegmentedSum(t, b, a.p, o.p, d.p, d.p + 1, m); }); line(name, o.host());
  });
  sizes<T>("segmented max", [](Random& r, int n, auto name) {
    const auto at = bounds(r, n, 900); const int m = int(at.size()) - 1; Device<int> d(at); Device<T> a(drawn<T>(r, n)), o(m);
    two([&](void* t, size_t& b) { return cub::DeviceSegmentedReduce::Reduce(t, b, a.p, o.p, m, d.p, d.p + 1, cuda::maximum<>{}, T(5)); }); line(name, o.host());
  });
  sizes<T>("unique by key", [](Random& r, int n, auto name) {
    Device<int> k(bounds(r, n, 4)); const int m = int(k.n); std::vector<int> i(m); for (int j = 0; j < m; j++) i[j] = j / 3;
    Device<int> g(i), u(m), c(1); Device<T> a(drawn<T>(r, m)), o(m);
    two([&](void* t, size_t& b) { return cub::DeviceSelect::UniqueByKey(t, b, g.p, a.p, u.p, o.p, c.p, m, cuda::std::equal_to<>{}); }); line(name, u.host(), o.host(), c.host());
  });
  sizes<T>("long runs", [](Random& r, int n, auto name) {
    std::vector<T> x(n); for (int i = 0; i < n; i++) x[i] = i && r.next() % 3 ? x[i - 1] : draw<T>(r); Device<T> a(x); Device<int> o(n), l(n), c(1);
    two([&](void* t, size_t& b) { return cub::DeviceRunLengthEncode::NonTrivialRuns(t, b, a.p, o.p, l.p, c.p, n); });
    const int m = c.host()[0]; auto y = o.host(), z = l.host(); y.resize(m); z.resize(m); line(name, y, z);
  });
  sizes<T>("flagged if", [](Random& r, int n, auto name) {
    Device<T> a(drawn<T>(r, n)), f(drawn<T>(r, n)), o(n); Device<int> c(1);
    two([&](void* t, size_t& b) { return cub::DeviceSelect::FlaggedIf(t, b, a.p, f.p, o.p, c.p, n, Small()); }); line(name, o.host(), c.host());
  });
}
#if CCCL_PART >= 10
template <class K, class... A> void start(int blocks, int threads, K kernel, A... args) {  // as CUB does it
  const cudaError_t e = THRUST_NS_QUALIFIER::cuda_cub::detail::triple_chevron(dim3(blocks), dim3(threads)).doit(kernel, args...); cudaDeviceSynchronize(); if (e) printf("error %d\n", int(e));
}
#endif
#if CCCL_PART > 10
struct Far2 { template <class T> __host__ __device__ bool operator()(const T& a, const T& b) const { return (a < T(0)) != (b < T(0)) || a > b; } };
#include "blocks.h"
#endif
#if CCCL_PART == 10
// A piece comes in bulk or by cp.async while the threads count to the barrier, and all read what has come
__global__ void pieces_by_barrier(const int* in, int* out, int words) {
  __shared__ __align__(16) int box[1024]; __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  if (!threadIdx.x) init(&bar, blockDim.x);
  __syncthreads();
  for (int round = 0; round < 6; round++) {
    if (round % 2 ? threadIdx.x < 4 : !threadIdx.x) {
      const int part = round % 2 ? words / 4 : words;
      cuda::memcpy_async(box + part * threadIdx.x, in + 64 * (blockIdx.x * 6 + round) + part * threadIdx.x, sizeof(int) * part, bar);
    }
    bar.arrive_and_wait();
    unsigned s = 0; for (int i = threadIdx.x; i < words; i += blockDim.x) s = s * 31 + unsigned(box[i]);
    out[(blockIdx.x * 6 + round) * blockDim.x + threadIdx.x] = int(s);
    bar.arrive_and_wait();
  }
  __syncthreads();
  if (!threadIdx.x) bar.~barrier();
}
struct Three { int a; float b; short c; };
__global__ void warps(const int* in, unsigned* out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32; unsigned* const o = out + 12 * t;
  const Three x{in[t], float(in[t] % 1000), short(in[t])};
  const Three up = cuda::device::warp_shuffle_up(x, 3), down = cuda::device::warp_shuffle_down<16>(x, 5), from = cuda::device::warp_shuffle_idx(x, (lane * 7 + 3) % 32);
  o[0] = up.a, o[1] = __float_as_uint(up.b), o[2] = unsigned(up.c), o[3] = down.a, o[4] = __float_as_uint(down.b), o[5] = from.a, o[6] = unsigned(from.c);
  o[7] = unsigned(cuda::device::warp_match_any(in[t] % 3)); o[8] = unsigned(cuda::device::warp_match_all(in[t] % 3)); o[9] = unsigned(cuda::device::warp_match_all(blockIdx.x));
  o[10] = unsigned(cuda::device::lane_mask::all_active());
  if (in[t] & 1) o[11] = unsigned(cuda::device::lane_mask{__activemask()}); else o[11] = ~unsigned(cuda::device::lane_mask{__activemask()});
}
__global__ void numbers(const float* in, float* out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x; typedef cuda::std::complex<float> C;
  const C a(in[4 * t], in[4 * t + 1]), b(in[4 * t + 2], in[4 * t + 3]); const C r[] = {a + b, a - b, conj(a), a * 2.0f, C(a == b, a != b)};
  for (int i = 0; i < 5; i++) out[10 * t + 2 * i] = r[i].real(), out[10 * t + 2 * i + 1] = r[i].imag();
}
void device_library() {
  Random r{99}; Device<int> in(drawn<int>(r, 8192)); Device<float> f(drawn<float>(r, 8192));
  for (int words : {4, 64, 1000}) { Device<int> o(4 * 6 * 96); start(4, 96, pieces_by_barrier, in.p, o.p, words); line("barrier " + std::to_string(words), o.host()); }
  Device<unsigned> w(12 * 512); start(4, 128, warps, in.p, w.p); line("warps", w.host());
  Device<float> c(10 * 1024); start(8, 128, numbers, f.p, c.p); line("complex", c.host());
}
#endif
int main() {
#if CCCL_PART == 0
  sorts<int>(); sorts<float>();
#elif CCCL_PART == 1
  sorts<uint8_t>(); sorts<unsigned long long>(); sorts<double>();
#elif CCCL_PART == 2
  reductions<int>(); reductions<float>(); reductions<double>(); reductions<int16_t>();
#elif CCCL_PART == 3
  scans<int>(); scans<unsigned long long>(); scans<uint8_t>();
#elif CCCL_PART == 4
  choices<int>(); choices<float>(); choices<unsigned long long>();
#elif CCCL_PART == 5
  others();
#elif CCCL_PART == 6
  with_thrust<int>();
#elif CCCL_PART == 7
  with_thrust<float>();
#elif CCCL_PART == 8
  pieces<int>(); pieces<float>(); pieces<unsigned long long>();
#elif CCCL_PART == 9
  segments<int>(); segments<float>(); segments<unsigned long long>(); curve();
#elif CCCL_PART == 10
  device_library();
#elif CCCL_PART == 11
  of_blocks<int>(); of_blocks<float>(); of_blocks<unsigned long long>();
#elif CCCL_PART == 12
  of_warps<int>(); of_warps<float>(); of_warps<unsigned long long>();
#endif
}
