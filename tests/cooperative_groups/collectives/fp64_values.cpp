// SPDX-License-Identifier: Apache-2.0
// One block per pair for both GB10 capture and scheduled CPU replay. Include the group header first to exercise include order.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <cstdio>
#include <cstring>

namespace cg = cooperative_groups;
namespace {
struct Max {
  __device__ double operator()(double a, double b) const { return a < b ? b : a; }
};
#ifndef __CUDACC__
struct MutableRef {
  double& operator()(double& a, const double&) const { return a; }
};
struct Ref {
  const double& operator()(const double& a, const double&) const { return a; }
};

template <class Group>
void unsafe_result(Group g, const char* mode) {
  if (!strcmp(mode, "reduce")) (void)cg::reduce(g, 1., Ref{});
  if (!strcmp(mode, "inclusive")) (void)cg::inclusive_scan(g, 1., Ref{});
  if (!strcmp(mode, "exclusive")) (void)cg::exclusive_scan(g, 1., Ref{});
}

#endif

template <class Group>
__device__ void pair_ops(Group group, const double x, double* row) {
  row[0] = cg::reduce(group, x, cg::plus<double>{});
  row[1] = cg::inclusive_scan(group, x);
  row[2] = cg::exclusive_scan(group, x);
  row[3] = cg::inclusive_scan(group, x, cg::plus<double>{});
  row[4] = cg::exclusive_scan(group, x, cg::plus<double>{});
  row[5] = cg::reduce(group, x, cg::less<double>{});
  row[6] = cg::reduce(group, x, Max{});
  row[7] = cg::inclusive_scan(group, x, Max{});
  row[8] = cg::exclusive_scan(group, x, Max{});
}

constexpr unsigned pairs = 576;
constexpr unsigned stride = 34 * 9;
__global__ void sweep(const double* inputs, double* outputs) {
  const unsigned t = threadIdx.x;
  double x = inputs[blockIdx.x * 2 + (t & 1)];
  double* base = outputs + blockIdx.x * stride;
  pair_ops(cg::tiled_partition<2>(cg::this_thread_block()), x, base + 9 * t);
  if (t == 2 || t == 31)
    pair_ops(cg::coalesced_threads(), x, base + 9 * (32 + (t & 1)));
}
}  // namespace

int main(int argc, char** argv) {
#ifndef __CUDACC__
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  if (argc == 2) {
    emu::run_grid(1, 32, 0, [=] {
      if (!strncmp(argv[1], "sparse-", 7)) {
        if (threadIdx.x == 2 || threadIdx.x == 31)
          unsafe_result(cg::coalesced_threads(), argv[1] + 7);
      } else {
        auto g = cg::tiled_partition<2>(cg::this_thread_block());
        if (!strcmp(argv[1], "mutable")) (void)cg::reduce(g, 1., MutableRef{});
        unsafe_result(g, argv[1]);
      }
    });
    return 2;
  }
#endif
  static double input[pairs * 2], output[pairs * stride];
  if (fread(input, 1, sizeof input, stdin) != sizeof input || getc(stdin) != EOF || ferror(stdin)) return 1;
#ifdef __CUDACC__
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
  fprintf(stderr, "%s sm_%d%d, %u pairs, %u FP64 words\n", prop.name, prop.major, prop.minor, pairs, pairs * stride);
  if (!strstr(prop.name, "GB10") || prop.major != 12 || prop.minor != 1) return 1;
  double *in, *out;
  if (cudaMalloc(&in, sizeof input) != cudaSuccess || cudaMalloc(&out, sizeof output) != cudaSuccess ||
      cudaMemcpy(in, input, sizeof input, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(out, 0xa5, sizeof output) != cudaSuccess) return 1;
  sweep<<<pairs, 32>>>(in, out);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(output, out, sizeof output, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(out) != cudaSuccess || cudaFree(in) != cudaSuccess) return 1;
#else
  emu::run_grid(pairs, 32, 0, [] { sweep(input, output); });
#endif
  return fwrite(output, 1, sizeof output, stdout) == sizeof output && !fflush(stdout) ? 0 : 1;
}
