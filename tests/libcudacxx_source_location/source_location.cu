// SPDX-License-Identifier: Apache-2.0
// cuda::std::source_location, __LINE__ and __FILE__ in a kernel: current() in the kernel, as a default argument (the place of the call),
// in a function of its own, and a default-constructed one. The same source for nvcc and for the emulator.
// source_location IN OUT: IN has one word that is not read; OUT gets 4 words of 8 bytes for each of 5 places: line, column, and
// FNV-1a hashes of function_name and of the file name without its folder.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/source_location>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
namespace cs = cuda::std;
__device__ uint64_t fnv(const char* s) { uint64_t h = 0xCBF29CE484222325ull; for (; *s; ++s) h = (h ^ uint8_t(*s)) * 0x100000001B3ull; return h; }
__device__ const char* base(const char* s) { const char* b = s; for (; *s; ++s) if (*s == '/') b = s + 1; return b; }
__device__ void put(uint64_t* o, cs::source_location l) { o[0] = l.line(); o[1] = l.column(); o[2] = fnv(l.function_name()); o[3] = fnv(base(l.file_name())); }
__device__ cs::source_location here(cs::source_location l = cs::source_location::current()) { return l; }
__device__ __noinline__ void callee(uint64_t* o) { put(o, cs::source_location::current()); }  // PLACE callee
#ifdef FAULT_LINE  // the lines counted from elsewhere
#line 900
#endif
struct Kernel { __device__ void operator()(uint64_t* o) const {
  if (threadIdx.x != 0) return;
  put(o, cs::source_location::current());  // PLACE current
  put(o + 4, here());  // PLACE call
  callee(o + 8);
  put(o + 12, cs::source_location{});  // no place: line 0, column 0 and empty names
  o[16] = __LINE__; o[17] = 0; o[18] = 0; o[19] = fnv(base(__FILE__));  // PLACE macro
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t* out; uint64_t h[20]; FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&out, sizeof h) || cudaMemset(out, 0xC3, sizeof h)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(1)), Kernel{}, out); stream.sync();
  if (cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost) || std::fwrite(h, 8, 20, to) != 20) return 1;
  return std::fclose(to);
}
