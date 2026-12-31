// SPDX-License-Identifier: Apache-2.0
// add_sat.cu IN OUT: cuda::std::saturating_add of <cuda/std/numeric> of CUDA 13.5 in a kernel. Its device code is inline PTX of libcu++ itself:
// add.sat.s32, add.sat.u32, add.sat.s8x4, add.sat.u8x4, add.sat.s16x2, add.sat.u16x2 (cuda/std/__numeric/saturating_add.h).
// IN: N pairs of 32-bit words. OUT: 6 x N words, one form after the other. Same source for nvcc (sm_121a) and for the emulator by docs/CCCL.md.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/numeric>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Kernel { __device__ void operator()(const uint32_t* in, uint32_t* out, int n) const {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const uint32_t a = in[2 * i], b = in[2 * i + 1];
  out[0 * n + i] = uint32_t(cuda::std::saturating_add(int32_t(a), int32_t(b)));
  out[1 * n + i] = cuda::std::saturating_add(a, b);
  out[2 * n + i] = uint8_t(cuda::std::saturating_add(int8_t(a), int8_t(b)));
  out[3 * n + i] = cuda::std::saturating_add(uint8_t(a), uint8_t(b));
  out[4 * n + i] = uint16_t(cuda::std::saturating_add(int16_t(a), int16_t(b)));
  out[5 * n + i] = cuda::std::saturating_add(uint16_t(a), uint16_t(b));
} };
int main(int argc, char** argv) {
  FILE* f = argc == 3 ? std::fopen(argv[1], "rb") : nullptr; if (!f) return 1;
  std::vector<uint32_t> in; uint32_t w; while (std::fread(&w, 4, 1, f) == 1) in.push_back(w); std::fclose(f);
  const int n = int(in.size() / 2); std::vector<uint32_t> out(6 * size_t(n));
  cuda::stream stream{cuda::devices[0]}; uint32_t *din, *dout;
  if (cudaMalloc(&din, in.size() * 4) || cudaMalloc(&dout, out.size() * 4) || cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims((n + 127) / 128)), Kernel{}, (const uint32_t*)din, dout, n); stream.sync();
  if (cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost)) return 1;
  FILE* o = std::fopen(argv[2], "wb"); return !o || std::fwrite(out.data(), 4, out.size(), o) != out.size() || std::fclose(o);
}
