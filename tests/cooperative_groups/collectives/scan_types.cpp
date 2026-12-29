// SPDX-License-Identifier: Apache-2.0
// Compile each probe in isolation. Instantiate the implementations as well
// as checking their declared result types. Never run reference-return probes.
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <type_traits>

namespace cg = cooperative_groups;
struct Max {
  __device__ double operator()(double a, double b) const { return a > b ? a : b; }
};
struct Ref {
  __device__ double& operator()(double& a, const double&) const { return a; }
};
struct ConstRef {
  __device__ const double& operator()(const double& a, const double&) const { return a; }
};
struct Rvalue {
  __device__ double&& operator()(double& a, const double&) const { return static_cast<double&&>(a); }
};
struct MutableArgs {
  __device__ double operator()(double& a, double& b) const { return a + b; }
};
struct Wrong {
  __device__ float operator()(double, double) const { return 0; }
};
struct NoResult {
  __device__ void operator()(double, double) const {}
};
struct Proxy { __device__ operator double() const { return 0.; } };
struct Convertible {
  __device__ Proxy operator()(double, double) const { return {}; }
};
template <class Tag>
struct Tagged {
  __device__ double operator()(double a, double b) const { return a + b; }
};

__global__ void probe(double* p) {
#if CG_PROBE_SPARSE
  auto g = cg::coalesced_threads();
#else
  auto g = cg::tiled_partition<16>(cg::this_thread_block());
#endif
  double x = *p;
#if CG_PROBE_KIND == 0
  auto op = cg::plus<double>{};
#elif CG_PROBE_KIND == 1
  auto op = Max{};
#elif CG_PROBE_KIND == 2
  auto op = Ref{};
#elif CG_PROBE_KIND == 3
  auto op = ConstRef{};
#elif CG_PROBE_KIND == 4
  auto op = Rvalue{};
#elif CG_PROBE_KIND == 5
  auto op = MutableArgs{};
#elif CG_PROBE_KIND == 6
  auto op = Wrong{};
#elif CG_PROBE_KIND == 7
  auto op = NoResult{};
#elif CG_PROBE_KIND == 8
  auto op = Convertible{};
#elif CG_PROBE_KIND == 9
  auto op = Tagged<int>{};
#elif CG_PROBE_KIND == 10
  auto op = cg::plus<float>{};
#elif CG_PROBE_KIND == 11
  auto op = cg::bit_xor<double>{};
#elif CG_PROBE_KIND == 12
  const auto op = cg::less<double>{};
#elif CG_PROBE_KIND == 13
  auto op = [](double a, double b) { return a + b; };
#else
#error unknown callable
#endif
  static_assert(std::is_same_v<decltype(cg::CG_PROBE_OP(g, x, op)), decltype(op(x, x))>);
  (void)cg::CG_PROBE_OP(g, x, op);
}
