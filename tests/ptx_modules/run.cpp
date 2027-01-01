// SPDX-License-Identifier: Apache-2.0
// Loads a module and prints a digest of what each of its kernels k0, k1, ... writes. The same source for the driver of a GB10, with the module that ptxas made, and for the emulator, with its text
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static void done(CUresult r, int line) {
  if (!r) return;
  const char* text = "";
  cuGetErrorString(r, &text);
  printf("line %d: %d %s\n", line, r, text);
  exit(1);
}
#define DO(x) done(x, __LINE__)
static uint64_t digest(const std::vector<uint64_t>& v) {
  uint64_t d = 1469598103934665603ull;
  for (uint64_t x : v) d = (d ^ x) * 1099511628211ull, d ^= d >> 29;
  return d;
}

int main(int count, char** given) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::ifstream file(given[1], std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  DO(cuInit(0));
  CUdevice device;
  CUcontext context;
  DO(cuDeviceGet(&device, 0));
  DO(cuDevicePrimaryCtxRetain(&context, device));
  DO(cuCtxSetCurrent(context));
  CUmodule module;
  DO(cuModuleLoadData(&module, text.data()));

  // Numbers that matter for one type or another, then all pairs of them, and random ones behind
  const uint64_t odd[] = {0, 1, 2, 3, 7, 15, 16, 31, 32, 33, 63, 64, 65, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, ~0ull,
                          0x3F800000, 0xBF800000, 0x3F000000, 0x40490FDB, 0x00000001, 0x007FFFFF, 0x80000001, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC12345, 0x7F812345, 0x4F000000, 0x5F800000,
                          0x3FF0000000000000, 0xBFF8000000000000, 0x0000000000000007, 0x000FFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000001, 0xFFF4000012345678, 0x41DFFFFFFFC00000,
                          0x3C003C00, 0x7C00FC00, 0x7E0103FF, 0x47F00000, 0x33000001, 0x38000000};
  const size_t k = sizeof odd / sizeof *odd, n = k * k + 1500;
  std::vector<uint64_t> a(n), b(n), c(n);
  uint64_t x = 1;
  const auto draw = [&] { return x = x * 6364136223846793005ull + 1442695040888963407ull, x ^ x >> 31; };
  for (size_t i = 0; i < n; i++) a[i] = i < k * k ? odd[i % k] : draw(), b[i] = i < k * k ? odd[i / k] : draw(), c[i] = i % 3 ? odd[i * 7 % k] : draw();
  CUdeviceptr at[4];
  for (auto& p : at) DO(cuMemAlloc(&p, 2 * n * 8));
  DO(cuMemcpyHtoD(at[1], a.data(), n * 8));
  DO(cuMemcpyHtoD(at[2], b.data(), n * 8));
  DO(cuMemcpyHtoD(at[3], c.data(), n * 8));
  int many = int(n);
  for (int i = 0;; i++) {
    CUfunction f;
    if (cuModuleGetFunction(&f, module, ("k" + std::to_string(i)).c_str())) break;
    std::vector<uint64_t> out(n);
    DO(cuMemsetD8(at[0], 0, 2 * n * 8));
    void* parameters[] = {&at[0], &at[1], &at[2], &at[3], &many};
    DO(cuLaunchKernel(f, unsigned(n + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, parameters, nullptr));
    DO(cuCtxSynchronize());
    DO(cuMemcpyDtoH(out.data(), at[0], n * 8));
    printf("%016llx\n", static_cast<unsigned long long>(digest(out)));
    if (count > 2 && atoi(given[2]) == i)
      for (size_t j = 0; j < n; j++) printf("  %016llx %016llx %016llx: %016llx\n", (unsigned long long)a[j], (unsigned long long)b[j], (unsigned long long)c[j], (unsigned long long)out[j]);
  }
  DO(cuModuleUnload(module));
}
