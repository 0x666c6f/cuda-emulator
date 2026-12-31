// SPDX-License-Identifier: Apache-2.0
#include "kernel.cu"
#include <stdio.h>
#include <vector>
int main(int argc, char** argv) {
  FILE* const f = argc == 2 ? fopen(argv[1], "rb") : nullptr;
  if (!f) return 2;
  std::vector<Lane> lanes;
  for (Lane l; fread(&l, sizeof l, 1, f) == 1;) lanes.push_back(l);
  const uint32_t blocks = uint32_t(lanes.size() / kLanes);
  std::vector<uint32_t> out(lanes.size() * kWords, kUnset);
#ifdef CUDA_EMU_NVCC
  alignas(128) static uint8_t region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, kLanes, 0, [&] { votes(lanes.data(), out.data()); });
#else
  Lane* a;
  uint32_t* b;
  if (cudaMalloc(&a, lanes.size() * sizeof(Lane)) || cudaMalloc(&b, out.size() * 4) || cudaMemcpy(a, lanes.data(), lanes.size() * sizeof(Lane), cudaMemcpyHostToDevice) || cudaMemcpy(b, out.data(), out.size() * 4, cudaMemcpyHostToDevice)) return 3;
  votes<<<blocks, kLanes>>>(a, b);
  if (cudaGetLastError() || cudaMemcpy(out.data(), b, out.size() * 4, cudaMemcpyDeviceToHost)) return 4;
#endif
  return fwrite(out.data(), 4, out.size(), stdout) != out.size();
}
