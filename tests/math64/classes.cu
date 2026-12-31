// SPDX-License-Identifier: Apache-2.0
// nan(const char*), copysign and the classes of a double: for nvcc and for the emulator.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "device_math64.h"
#endif

constexpr int kTags = 26, kNumbers = 14;
struct Data {
  char tag[kTags][24];
  double x[kNumbers];
  uint64_t nans[kTags + 3], classes[kNumbers][4], signs[kNumbers][kNumbers];
};

__device__ uint64_t bits(double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof b);
  return b;
}
__global__ void classes(Data* d) {
  if (threadIdx.x) return;
  for (int i = 0; i < kTags; i++) d->nans[i] = bits(nan(d->tag[i]));
  d->nans[kTags] = bits(nan("")), d->nans[kTags + 1] = bits(nan("0x1fffffffffffff")), d->nans[kTags + 2] = bits(std::nan("77"));
  for (int i = 0; i < kNumbers; i++) {
    const double x = d->x[i];
    d->classes[i][0] = __isinf(x), d->classes[i][1] = __isnan(x), d->classes[i][2] = __finite(x), d->classes[i][3] = __signbit(x);
    for (int j = 0; j < kNumbers; j++) d->signs[i][j] = bits(j & 1 ? std::copysign(x, d->x[j]) : copysign(x, d->x[j]));
  }
}

int main() {
  const char* tags[kTags] = {"", "123", "0xabc", "0XABC", "abc", "0x", "0xg", "012", "09", "08", "4503599627370497", "2251799813685249", "0xfffffffffffffffff", "18446744073709551616", " 1", "1 ", "-1", "+1",
                             "12a", "0x12g", "0", "00", "a_b", "0x7ffffffffffff", "0x8000000000000", "0777"};
  const uint64_t numbers[kNumbers] = {0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001, 0xFFF0000000000001, 0x7FF8000000000123, 0xFFFFFFFFFFFFFFFF, 0, 0x8000000000000000, 1, 0x800FFFFFFFFFFFFF, 0x0010000000000000,
                                      0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 0xC000000000000000};
  Data* d;
#ifdef __CUDACC__
  cudaMallocManaged(&d, sizeof *d);
#else
  static Data data;
  d = &data;
#endif
  memset(d, 0, sizeof *d);
  for (int i = 0; i < kTags; i++) strcpy(d->tag[i], tags[i]);
  memcpy(d->x, numbers, sizeof numbers);
#ifdef __CUDACC__
  classes<<<1, 1>>>(d);
  if (cudaDeviceSynchronize() != cudaSuccess) return 1;
#else
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 32, 0, [&] { classes(d); });
#endif
  for (int i = 0; i < kTags + 3; i++) printf("nan %d %016llx\n", i, (unsigned long long)d->nans[i]);
  for (int i = 0; i < kNumbers; i++) {
    printf("%016llx: inf %d nan %d finite %d sign %d, signs", (unsigned long long)numbers[i], int(d->classes[i][0]), int(d->classes[i][1]), int(d->classes[i][2]), int(d->classes[i][3]));
    for (int j = 0; j < kNumbers; j++) printf(" %016llx", (unsigned long long)d->signs[i][j]);
    printf("\n");
  }
}
