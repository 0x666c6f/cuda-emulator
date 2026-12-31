// SPDX-License-Identifier: Apache-2.0
// Written by generate.py from mixed.cu.in. The same source runs on a GB10 (nvcc -arch=sm_121a) and through tools/inline_ptx.py.
// mixed [dump FILE]: prints the SHA-256 of each form in each of the 17 blocks; dump also writes every row (FORMS floats each).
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

constexpr unsigned forms = 56;
constexpr unsigned blocks = 17;  // 16 of every 16-bit operand against one chosen pair, then one of random operands
constexpr unsigned rows = blocks * 65536u;

// The FP32 operand c of block k, and the second 16-bit operand b of fma
__host__ __device__ inline uint32_t c_bits(unsigned k) {
  constexpr uint32_t c[16] = {0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0xbf400000u, 0x3fc00001u, 0xb3800000u, 0x00000001u,
                              0x80800000u, 0x477fe000u, 0xff7fffffu, 0x7f7fffffu, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0xff812345u};
  return c[k];
}
__host__ __device__ inline uint16_t b_bits(unsigned k) {
  constexpr uint16_t b[16] = {0x3c00, 0xbc00, 0x3c01, 0x0001, 0x7bff, 0x8000, 0x0000, 0x4200,
                              0x3555, 0x7c00, 0x7f80, 0xfe01, 0x0400, 0x0080, 0xc800, 0x5bff};
  return b[k];
}
__host__ __device__ inline uint64_t mix(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

__device__ void row(unsigned i, float* out) {
  const unsigned k = i >> 16;
  uint16_t a = uint16_t(i), b;
  uint32_t cb;
  if (k < 16) {
    b = b_bits(k);
    cb = c_bits(k);
  } else {
    const uint64_t h = mix(i);
    a = uint16_t(h);
    b = uint16_t(h >> 16);
    cb = uint32_t(h >> 32);
  }
  float c;
  memcpy(&c, &cb, 4);
  asm volatile("add.f32.f16 %0, %1, %2;" : "=f"(out[0]) : "h"(a), "f"(c));
  asm volatile("add.f32.bf16 %0, %1, %2;" : "=f"(out[1]) : "h"(a), "f"(c));
  asm volatile("add.sat.f32.f16 %0, %1, %2;" : "=f"(out[2]) : "h"(a), "f"(c));
  asm volatile("add.sat.f32.bf16 %0, %1, %2;" : "=f"(out[3]) : "h"(a), "f"(c));
  asm volatile("add.rn.f32.f16 %0, %1, %2;" : "=f"(out[4]) : "h"(a), "f"(c));
  asm volatile("add.rn.f32.bf16 %0, %1, %2;" : "=f"(out[5]) : "h"(a), "f"(c));
  asm volatile("add.rn.sat.f32.f16 %0, %1, %2;" : "=f"(out[6]) : "h"(a), "f"(c));
  asm volatile("add.rn.sat.f32.bf16 %0, %1, %2;" : "=f"(out[7]) : "h"(a), "f"(c));
  asm volatile("add.rz.f32.f16 %0, %1, %2;" : "=f"(out[8]) : "h"(a), "f"(c));
  asm volatile("add.rz.f32.bf16 %0, %1, %2;" : "=f"(out[9]) : "h"(a), "f"(c));
  asm volatile("add.rz.sat.f32.f16 %0, %1, %2;" : "=f"(out[10]) : "h"(a), "f"(c));
#ifdef MUTANT
  asm volatile("add.rn.sat.f32.bf16 %0, %1, %2;" : "=f"(out[11]) : "h"(a), "f"(c));
#else
  asm volatile("add.rz.sat.f32.bf16 %0, %1, %2;" : "=f"(out[11]) : "h"(a), "f"(c));
#endif
  asm volatile("add.rm.f32.f16 %0, %1, %2;" : "=f"(out[12]) : "h"(a), "f"(c));
  asm volatile("add.rm.f32.bf16 %0, %1, %2;" : "=f"(out[13]) : "h"(a), "f"(c));
  asm volatile("add.rm.sat.f32.f16 %0, %1, %2;" : "=f"(out[14]) : "h"(a), "f"(c));
  asm volatile("add.rm.sat.f32.bf16 %0, %1, %2;" : "=f"(out[15]) : "h"(a), "f"(c));
  asm volatile("add.rp.f32.f16 %0, %1, %2;" : "=f"(out[16]) : "h"(a), "f"(c));
  asm volatile("add.rp.f32.bf16 %0, %1, %2;" : "=f"(out[17]) : "h"(a), "f"(c));
  asm volatile("add.rp.sat.f32.f16 %0, %1, %2;" : "=f"(out[18]) : "h"(a), "f"(c));
  asm volatile("add.rp.sat.f32.bf16 %0, %1, %2;" : "=f"(out[19]) : "h"(a), "f"(c));
  asm volatile("sub.f32.f16 %0, %1, %2;" : "=f"(out[20]) : "h"(a), "f"(c));
  asm volatile("sub.f32.bf16 %0, %1, %2;" : "=f"(out[21]) : "h"(a), "f"(c));
  asm volatile("sub.sat.f32.f16 %0, %1, %2;" : "=f"(out[22]) : "h"(a), "f"(c));
  asm volatile("sub.sat.f32.bf16 %0, %1, %2;" : "=f"(out[23]) : "h"(a), "f"(c));
  asm volatile("sub.rn.f32.f16 %0, %1, %2;" : "=f"(out[24]) : "h"(a), "f"(c));
  asm volatile("sub.rn.f32.bf16 %0, %1, %2;" : "=f"(out[25]) : "h"(a), "f"(c));
  asm volatile("sub.rn.sat.f32.f16 %0, %1, %2;" : "=f"(out[26]) : "h"(a), "f"(c));
  asm volatile("sub.rn.sat.f32.bf16 %0, %1, %2;" : "=f"(out[27]) : "h"(a), "f"(c));
  asm volatile("sub.rz.f32.f16 %0, %1, %2;" : "=f"(out[28]) : "h"(a), "f"(c));
  asm volatile("sub.rz.f32.bf16 %0, %1, %2;" : "=f"(out[29]) : "h"(a), "f"(c));
  asm volatile("sub.rz.sat.f32.f16 %0, %1, %2;" : "=f"(out[30]) : "h"(a), "f"(c));
  asm volatile("sub.rz.sat.f32.bf16 %0, %1, %2;" : "=f"(out[31]) : "h"(a), "f"(c));
  asm volatile("sub.rm.f32.f16 %0, %1, %2;" : "=f"(out[32]) : "h"(a), "f"(c));
  asm volatile("sub.rm.f32.bf16 %0, %1, %2;" : "=f"(out[33]) : "h"(a), "f"(c));
  asm volatile("sub.rm.sat.f32.f16 %0, %1, %2;" : "=f"(out[34]) : "h"(a), "f"(c));
  asm volatile("sub.rm.sat.f32.bf16 %0, %1, %2;" : "=f"(out[35]) : "h"(a), "f"(c));
  asm volatile("sub.rp.f32.f16 %0, %1, %2;" : "=f"(out[36]) : "h"(a), "f"(c));
  asm volatile("sub.rp.f32.bf16 %0, %1, %2;" : "=f"(out[37]) : "h"(a), "f"(c));
  asm volatile("sub.rp.sat.f32.f16 %0, %1, %2;" : "=f"(out[38]) : "h"(a), "f"(c));
  asm volatile("sub.rp.sat.f32.bf16 %0, %1, %2;" : "=f"(out[39]) : "h"(a), "f"(c));
  asm volatile("fma.rn.f32.f16 %0, %1, %2, %3;" : "=f"(out[40]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(out[41]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rn.sat.f32.f16 %0, %1, %2, %3;" : "=f"(out[42]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rn.sat.f32.bf16 %0, %1, %2, %3;" : "=f"(out[43]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rz.f32.f16 %0, %1, %2, %3;" : "=f"(out[44]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rz.f32.bf16 %0, %1, %2, %3;" : "=f"(out[45]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rz.sat.f32.f16 %0, %1, %2, %3;" : "=f"(out[46]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rz.sat.f32.bf16 %0, %1, %2, %3;" : "=f"(out[47]) : "h"(a), "h"(b), "f"(c));
#ifdef MUTANT
  asm volatile("fma.rp.f32.f16 %0, %1, %2, %3;" : "=f"(out[48]) : "h"(a), "h"(b), "f"(c));
#else
  asm volatile("fma.rm.f32.f16 %0, %1, %2, %3;" : "=f"(out[48]) : "h"(a), "h"(b), "f"(c));
#endif
  asm volatile("fma.rm.f32.bf16 %0, %1, %2, %3;" : "=f"(out[49]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rm.sat.f32.f16 %0, %1, %2, %3;" : "=f"(out[50]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rm.sat.f32.bf16 %0, %1, %2, %3;" : "=f"(out[51]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rp.f32.f16 %0, %1, %2, %3;" : "=f"(out[52]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rp.f32.bf16 %0, %1, %2, %3;" : "=f"(out[53]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rp.sat.f32.f16 %0, %1, %2, %3;" : "=f"(out[54]) : "h"(a), "h"(b), "f"(c));
  asm volatile("fma.rp.sat.f32.bf16 %0, %1, %2, %3;" : "=f"(out[55]) : "h"(a), "h"(b), "f"(c));
}

#ifdef __CUDACC__
__global__ void panel(float* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  float r[forms];
  row(i, r);
  for (unsigned f = 0; f < forms; ++f) out[size_t(i) * forms + f] = r[f];
}

static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}
#endif

// SHA-256 (FIPS 180-4) of the little-endian words of one form in one block
struct Sha {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  unsigned char buf[64];
  uint64_t n = 0;
  static uint32_t r(uint32_t x, int s) { return x >> s | x << (32 - s); }
  void block(const unsigned char* p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu,
        0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau,
        0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u,
        0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = k + (r(e, 6) ^ r(e, 11) ^ r(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      const uint32_t t2 = (r(a, 2) ^ r(a, 13) ^ r(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      k = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += k;
  }
  void add(const void* data, size_t len) {
    const auto* p = static_cast<const unsigned char*>(data);
    while (len--) {
      buf[n++ % 64] = *p++;
      if (n % 64 == 0) block(buf);
    }
  }
  void hex(char* out) {
    const uint64_t bits = n * 8;
    const unsigned char one = 0x80, zero = 0;
    add(&one, 1);
    while (n % 64 != 56) add(&zero, 1);
    for (int i = 7; i >= 0; --i) {
      const unsigned char byte = uint8_t(bits >> (8 * i));
      add(&byte, 1);
    }
    for (int i = 0; i < 8; ++i) snprintf(out + 8 * i, 9, "%08x", h[i]);
  }
};

int main(int argc, char** argv) {
  std::vector<float> out(size_t(rows) * forms);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  fprintf(stderr, "%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, CUDART_VERSION);
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  float* device;
  check(cudaMalloc(&device, out.size() * sizeof(float)));
  panel<<<rows / 128, 128>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), device, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  for (unsigned i = 0; i < rows; ++i) row(i, &out[size_t(i) * forms]);
#endif
  for (unsigned k = 0; k < blocks; ++k)
    for (unsigned f = 0; f < forms; ++f) {
      Sha sha;
      for (unsigned i = k * 65536u; i < (k + 1) * 65536u; ++i) {
        uint32_t word;
        memcpy(&word, &out[size_t(i) * forms + f], 4);
        const unsigned char le[4] = {uint8_t(word), uint8_t(word >> 8), uint8_t(word >> 16), uint8_t(word >> 24)};
        sha.add(le, 4);
      }
      char hex[65];
      sha.hex(hex);
      printf("%u %u %s\n", k, f, hex);
    }
  if (argc == 3 && !strcmp(argv[1], "dump")) {
    FILE* file = fopen(argv[2], "wb");
    if (!file || fwrite(out.data(), sizeof(float), out.size(), file) != out.size() || fclose(file)) return 3;
  }
}
