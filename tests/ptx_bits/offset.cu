// SPDX-License-Identifier: Apache-2.0
// Paired CUDA compiler probe. Keep raw register PTX observations separate from
// the language intrinsic and foldable constants. No emulation of host __fns here.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
using U = uint32_t;
constexpr U width = 64, total = (65536 + 2048) * 32;
struct Input {
  U mask, base, offset;
};
struct Output {
  U found, fixed, literal;
};
static_assert(sizeof(Input) == 12 && sizeof(Output) == 12);

__global__ void selections(const Input* src, Output* dst) {
  for (U id = blockIdx.x * width + threadIdx.x; id < total; id += gridDim.x * width) {
    const Input a = src[id];
    U value, fixed, literal;
#ifdef MEASURE_NATIVE
    value = __fns(a.mask, a.base, int(a.offset));
    fixed = __fns(a.mask, a.base, (-2147483647 - 1));
    literal = __fns(a.mask, a.base, int(0x80000000u));
#else
    asm volatile("fns.b32 %0, %1, %2, %3;" : "=r"(value) : "r"(a.mask), "r"(a.base), "r"(a.offset));
    asm volatile("fns.b32 %0, %1, %2, %3;" : "=r"(fixed) : "r"(a.mask), "r"(a.base), "r"(0x80000000u));
    asm volatile("fns.b32 %0, %1, %2, 0x80000000;" : "=r"(literal) : "r"(a.mask), "r"(a.base));
#endif
    dst[id] = {value, fixed, literal};
  }
}
template <class T>
void save(const char* name, const std::vector<T>& data) {
  FILE* f = std::fopen(name, "wb");
  if (!f || std::fwrite(data.data(), sizeof(T), data.size(), f) != data.size() || std::fclose(f)) std::exit(5);
}
#ifdef __CUDACC__
void check(cudaError_t code) {
  if (code != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
    std::exit(3);
  }
}
#endif
}  // namespace

int main() {
  std::vector<Input> in(total);
  std::vector<Output> out(total);
  const U rails[] = {0, 1, ~0u, 32, -32u, 33, -33u, 0x80000000u, 0x80000001u,
                     0x7fffffffu, 0x80000020u, 0x7fffffe0u, 0xffu, -255u, 0xffffu, -65535u};
  for (U i = 0; i < total; ++i) {
    // All duplicated halfword patterns at every base. Also include one-hots,
    // inverse one-hots, empty, full and alternating words in both directions.
    const U k = i / 32, j = i % 32, h = k & 127;
    U mask = (k - 2048) * 65537u;
    if (k < 16 * 128) {
      mask = h < 32 ? 1u << h : h < 64 ? ~(1u << (h - 32)) : h & 1 ? ~0u : 0u;
    }
    const U offset = k < 16 * 128 ? rails[k / 128] : k < 32768 + 2048 ? k % 81 - 40u : 0x80000000u;
    in[i] = {mask, j, offset};
  }
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Input* src;
  Output* dst;
  check(cudaMalloc(&src, in.size() * sizeof(Input)));
  check(cudaMalloc(&dst, out.size() * sizeof(Output)));
  check(cudaMemcpy(src, in.data(), in.size() * sizeof(Input), cudaMemcpyHostToDevice));
  check(cudaMemset(dst, 0xa5, out.size() * sizeof(Output)));
  selections<<<total / width, width>>>(src, dst);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), dst, out.size() * sizeof(Output), cudaMemcpyDeviceToHost));
  check(cudaFree(src));
  check(cudaFree(dst));
#else
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof(storage));
  emu::run_grid(dim3(1), dim3(width), 0, [&] { selections(in.data(), out.data()); });
#endif
  save("offset.in", in);
  save("offset.out", out);
  U extreme = 0, nonzero = 0, different = 0, fixed_nonzero = 0, literal_nonzero = 0;
  for (U i = 0; i < total; ++i) {
    if (in[i].offset == 0x80000000u) {
      ++extreme;
      nonzero += out[i].found != 0;
      different += out[i].found != out[i].fixed;
    }
    fixed_nonzero += out[i].fixed != 0;
    literal_nonzero += out[i].literal != 0;
  }
  std::printf("rows %u dynamic_min %u nonzero %u fixed_nonzero %u literal_nonzero %u disagree %u\n",
              total, extreme, nonzero, fixed_nonzero, literal_nonzero, different);
}
