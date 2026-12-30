// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#include "add_bf16x2.h"
#include "e2m1x2.h"
#define DEVICE
#endif

using Word = uint32_t;
constexpr unsigned expansions = 256;
constexpr unsigned max_pairs = 1u << 17;
struct Pair { Word a, b; };
static_assert(sizeof(Pair) == 8);

DEVICE Word add(Pair in) {
#ifdef __CUDACC__
  Word result;
  asm volatile("add.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(in.a), "r"(in.b));
  return result;
#else
  return emu::add_rn_bf16x2(in.a, in.b);
#endif
}

DEVICE Word expand(Word code) {
#ifdef __CUDACC__
  Word result;
  asm volatile("{ .reg .b8 packed; cvt.u8.u32 packed,%1; cvt.rn.f16x2.e2m1x2 %0,packed; }"
               : "=r"(result) : "r"(code));
  return result;
#else
  return emu::cvt_rn_f16x2_e2m1x2(static_cast<uint8_t>(code));
#endif
}

DEVICE Word evaluate(const Pair* in, unsigned count, unsigned index) {
  return index < count ? add(in[index]) : expand(index - count);
}

#ifdef __CUDACC__
__global__ void replay(const Pair* in, unsigned count, Word* out) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count + expansions) out[index] = evaluate(in, count, index);
}

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
  const std::streamoff bytes = input.tellg();
  constexpr std::streamoff pair_bytes = sizeof(Pair);
  if (bytes <= 0 || bytes % pair_bytes != 0 || bytes > max_pairs * pair_bytes) return 3;
  const unsigned count = bytes / sizeof(Pair);
  std::vector<Pair> operands(count);
  std::vector<Word> results(count + expansions);
  const size_t result_bytes = results.size() * sizeof(Word);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(operands.data()), bytes)) return 4;
#ifdef __CUDACC__
  int devices;
  check(cudaGetDeviceCount(&devices));
  if (devices != 1) return 5;
  cudaDeviceProp hardware{};
  check(cudaGetDeviceProperties(&hardware, 0));
  if (hardware.major != 12 || hardware.minor != 1 || !std::strstr(hardware.name, "GB10")) return 6;
  Pair* device_input;
  Word* device_output;
  check(cudaMalloc(&device_input, bytes));
  check(cudaMalloc(&device_output, result_bytes));
  check(cudaMemcpy(device_input, operands.data(), bytes, cudaMemcpyHostToDevice));
  replay<<<(results.size() + 127) / 128, 128>>>(device_input, count, device_output);
  check(cudaGetLastError());
  check(cudaMemcpy(results.data(), device_output, result_bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device_output));
  check(cudaFree(device_input));
  std::fprintf(stderr, "%s CUDA runtime %d\n", hardware.name, CUDART_VERSION);
#else
  for (unsigned index = 0; index < results.size(); ++index) {
    Word result = evaluate(operands.data(), count, index);
#ifdef SWAP_OUTPUT_LANES
    result = (result << 16) | (result >> 16);
#endif
    results[index] = result;
  }
#endif
  std::ofstream output(argv[2], std::ios::binary);
  return output.write(reinterpret_cast<const char*>(results.data()), result_bytes).flush() ? 0 : 7;
}
