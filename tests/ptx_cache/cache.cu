// SPDX-License-Identifier: Apache-2.0
// Same PTX source on the device and in CTest. GB10 also runs the CUDA intrinsics
// directly, giving a reference independent of register constraints and packing.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
using Byte = unsigned char;
#include "count.inc"
constexpr U rows = 2048;
struct alignas(16) Word { Byte bytes[48]; };
using Words = std::vector<Word>;

// First 16 bytes record the accessed bytes. The next 32 record the full
// destination registers on loads. A store has garbage in unused high bits.
template <unsigned B, class T, unsigned N>
__device__ void loaded(Byte* to, const T (&v)[N]) {
  static_assert(B <= sizeof(T) && sizeof(v) <= 32);
  for (unsigned i = 0; i < N; ++i) memcpy(to + i * B, v + i, B);
  memcpy(to + 16, v, sizeof(v));
}

template <unsigned B, class T, unsigned N>
__device__ void source(const Byte* from, T (&v)[N]) {
  for (unsigned i = 0; i < N; ++i) {
    memset(v + i, 0xde, sizeof(T));
    memcpy(v + i, from + i * B, B);
  }
}

__global__ void raw(const Word* in, Word* out) {
  const U op = blockIdx.x;
  for (U j = threadIdx.x; j < rows; j += blockDim.x) {
    const Byte* from = in[(j * 17 + 3 * op) % rows].bytes;
    Byte* to = out[op * rows + j].bytes;
    switch (op) {
#include "raw.inc"
    }
  }
}

#ifdef __CUDACC__
__global__ void native(const Word* in, Word* out) {
  const U op = blockIdx.x;
  for (U j = threadIdx.x; j < rows; j += blockDim.x) {
    const Byte* from = in[(j * 17 + 3 * op) % rows].bytes;
    Byte* to = out[op * rows + j].bytes;
    switch (op) {
#include "native.inc"
    }
  }
}
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif

static void save(const char* name, const Words& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(Word), data.size(), f) != data.size() || fclose(f)) std::exit(3);
}

static void generate(Words& input) {
  constexpr uint64_t bounds[] = {
    0, 0x8000000000000000ull, 1, 0x8000000000000001ull, 0x000fffffffffffffull,
    0x0010000000000000ull, 0x7fefffffffffffffull, 0x7ff0000000000000ull, 0xfff0000000000000ull,
    0x7ff0123456789abcull, 0xfffedcba98765432ull, 0xfff0123456789000ull, 0x8000000100000001ull,
    0x00800000007fffffull, 0x7f800000ff800000ull, 0xff8001237fc32101ull,
    0x7c00fc007e017c01ull, 0x7f80ff807fc17f81ull, 0x8001000180000000ull, 0xffffffffffffffffull,
  };
  U state = 0x7584ec41u;
  for (U i = 0; i < rows; ++i) {
    for (U k = 0; k < sizeof(Word); ++k) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      input[i].bytes[k] = i < 256 ? Byte(i + k * 53) : Byte(state);
    }
    if (i >= 256 && i < 256 + sizeof(bounds) / 8) {
      memcpy(input[i].bytes, &bounds[i - 256], 8);
      memcpy(input[i].bytes + 8, &bounds[255 + sizeof(bounds) / 8 - i], 8);
    }
  }
}

int main() {
  Words in(rows), out(operations * rows);
  generate(in);
  save("cache.in", in);
  const size_t ins = in.size() * sizeof(Word), outs = out.size() * sizeof(Word);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  Word *x, *y;
  check(cudaMalloc(&x, ins));
  check(cudaMalloc(&y, outs));
  check(cudaMemcpy(x, in.data(), ins, cudaMemcpyHostToDevice));
  check(cudaMemset(y, 0xa5, outs));
  native<<<operations, 32>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, outs, cudaMemcpyDeviceToHost));
  save("native.out", out);
  check(cudaMemset(y, 0xa5, outs));
  raw<<<operations, 32>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, outs, cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  memset(out.data(), 0xa5, outs);
  alignas(128) static thread_local U storage[4096];
  emu::shared_region(storage, sizeof storage);
  emu::weights(in.data(), ins);
  emu::run_grid(operations, 32, 0, [&] { raw(in.data(), out.data()); });
#endif
  save("cache.out", out);
}
