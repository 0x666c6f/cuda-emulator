// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_MAKE_UINT4
#define CUDA_EMU_INT_AS_FLOAT
#include "launch_ex.h"
// The fast math header declares host symbol aliases with GNU asm. Put
// those aliases before the PTX marker, the CUDA math macros after it.
#include "fast_math.h"
#include "ptx_traps.h"
#include "device_math.h"
#endif
#include "common.cuh"
#ifndef __CUDACC__
#include "cuda_builtins.h"
#endif

using U = uint32_t;
using BF = uint16_t;
using Words = std::vector<U>;
static constexpr U guard = 0x7f7f7f7fu;

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#endif

static void save(const char* name, const Words& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(U), data.size(), f) != data.size() || fclose(f)) std::exit(3);
}

static U step(U& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

// Sizes are in 32-bit words. Both paths use the same padding and guards.
class Buffers {
  size_t ins, outs;
 public:
  U *x = nullptr, *y = nullptr;
  Buffers(const Words& data, size_t count, size_t weights)
      : ins(data.size() * sizeof(U)), outs(count * sizeof(U)) {
#ifdef __CUDACC__
    (void)weights;
    cudaDeviceProp dev{};
    check(cudaGetDeviceProperties(&dev, 0));
    printf("%s sm_%d%d runtime %d\n", dev.name, dev.major, dev.minor, CUDART_VERSION);
    if (!strstr(dev.name, "GB10") || dev.major != 12 || dev.minor != 1) std::exit(4);
    check(cudaMalloc(&x, ins));
    check(cudaMalloc(&y, outs));
    check(cudaMemcpy(x, data.data(), ins, cudaMemcpyHostToDevice));
    check(cudaMemset(y, 0x7f, outs));
#else
    x = static_cast<U*>(std::aligned_alloc(256, (ins + 255) & ~size_t(255)));
    y = static_cast<U*>(std::aligned_alloc(256, (outs + 255) & ~size_t(255)));
    if (!x || !y) std::exit(4);
    memcpy(x, data.data(), ins);
    memset(y, 0x7f, outs);
    emu::weights(x, weights * sizeof(U));
#endif
  }
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  ~Buffers() {
#ifdef __CUDACC__
    check(cudaFree(x));
    check(cudaFree(y));
#else
    emu::weights(nullptr, 0);
    std::free(x);
    std::free(y);
#endif
  }
  Words result() {
    Words output(outs / 4);
#ifdef __CUDACC__
    check(cudaGetLastError());
    check(cudaMemcpy(output.data(), y, outs, cudaMemcpyDeviceToHost));
#else
    memcpy(output.data(), y, outs);
#endif
    return output;
  }
};

static void finite_output(const Words& output, U offset, U count) {
  U live = 0;
  for (U j = offset; j < offset + count; ++j) {
    if (output[j] == guard || (output[j] & 0x7fffffffu) >= 0x7f800000u) {
      fprintf(stderr, "missing or non-finite word at %u (%08x)\n", j, output[j]);
      std::exit(7);
    }
    live += (output[j] & 0x7fffffffu) != 0;
  }
  if (!live) std::exit(8);
  printf("%u of %u nonzero output words\n", live, count);
}
