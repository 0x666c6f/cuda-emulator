// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Word = uint32_t;
constexpr int lanes = 32;
constexpr int input_words = 10;
constexpr int output_words = 4;
constexpr int max_tiles = 1024;

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << cudaGetErrorString(status) << '\n';
    std::exit(1);
  }
}

template <int Bits>
__global__ void replay(const Word* in, Word* out) {
  const size_t lane = blockIdx.x * lanes + threadIdx.x;
  const Word* x = in + lane * input_words;
  Word* y = out + lane * output_words;
#define FORM(instruction) \
  asm volatile(instruction " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};" \
      : "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]) \
      : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]), \
        "r"(x[6]), "r"(x[7]), "r"(x[8]), "r"(x[9]))
  if constexpr (Bits == 4) {
    FORM("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32");
  } else {
    FORM("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32");
  }
#undef FORM
}

template <int Bits>
bool capture(const std::string& base) {
  std::ifstream input(base + ".in", std::ios::binary | std::ios::ate);
  const auto bytes = input.tellg();
  constexpr int tile_bytes = lanes * input_words * sizeof(Word);
  if (bytes <= 0 || bytes % tile_bytes != 0 || bytes > max_tiles * tile_bytes) return false;
  const int count = bytes / tile_bytes;
  std::vector<Word> host_input(bytes / sizeof(Word));
  std::vector<Word> host_output(count * lanes * output_words);
  const size_t result_bytes = host_output.size() * sizeof(Word);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(host_input.data()), bytes)) return false;

  Word *device_input, *device_output;
  check(cudaMalloc(&device_input, bytes));
  check(cudaMalloc(&device_output, result_bytes));
  check(cudaMemcpy(device_input, host_input.data(), bytes, cudaMemcpyHostToDevice));
  replay<Bits><<<count, lanes>>>(device_input, device_output);
  check(cudaGetLastError());
  check(cudaMemcpy(host_output.data(), device_output, result_bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device_output));
  check(cudaFree(device_input));
  std::ofstream output(base + ".gb10", std::ios::binary);
  return bool(output.write(reinterpret_cast<const char*>(host_output.data()), result_bytes).flush());
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int devices;
  check(cudaGetDeviceCount(&devices));
  if (devices != 1) return 3;
  cudaDeviceProp hardware{};
  check(cudaGetDeviceProperties(&hardware, 0));
  if (hardware.major != 12 || hardware.minor != 1 || !std::strstr(hardware.name, "GB10")) return 4;
  const std::string dir = argv[1];
  if (!capture<4>(dir + "/u4s4") || !capture<8>(dir + "/u8s8")) return 5;
  std::cout << hardware.name << " CUDA runtime " << CUDART_VERSION << '\n';
}
