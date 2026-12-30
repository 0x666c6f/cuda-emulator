// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#ifdef DEVICE
#include <cuda.h>
#define GPU(expr)                          \
  do {                                     \
    if ((expr) != CUDA_SUCCESS) {          \
      std::fprintf(stderr, "%s\n", #expr); \
      return 1;                            \
    }                                      \
  } while (0)
#else
#include "../replay.h"
#ifdef SWEEP
#include "sweep.inc"
#else
#include "transfer.inc"
#endif
#endif

namespace {
using U = std::uint32_t;
constexpr U width = 128, guard = 32;
#ifdef SWEEP
constexpr U groups = 512, cases = 1, active = 117, pitch = 128, dynamic = 2048;
constexpr char entry[] = "sweep";
#else
constexpr U groups = 19, cases = 4, active = 4, pitch = 4, dynamic = 0;
constexpr char entry[] = "transfer";
#endif
constexpr U inputs = width * groups * 4 + 2 * guard, outputs = width * groups * pitch + 2 * guard;
alignas(128) U src[inputs], dst[outputs];
}  // namespace

int main(int argc, char** argv) {
#ifndef DEVICE
  if (argc != 2 && argc != 3) return 2;
  const std::string fault = argc==3 ? argv[2] : "";
#else
  if (argc != 2) return 2;
  GPU(cuInit(0));
  CUdevice dev;
  GPU(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  GPU(cuDevicePrimaryCtxRetain(&ctx, dev));
  GPU(cuCtxSetCurrent(ctx));
  CUmodule module;
  GPU(cuModuleLoad(&module, argv[1]));
  CUfunction kernel;
  GPU(cuModuleGetFunction(&kernel, module, entry));
  CUdeviceptr in, out;
  GPU(cuMemAlloc(&in, sizeof(src)));
  GPU(cuMemAlloc(&out, sizeof(dst)));
  int nr, sm, resident;
  GPU(cuFuncGetAttribute(&nr, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
  GPU(cuFuncGetAttribute(&sm, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
  GPU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, width, dynamic));
  std::fprintf(stderr, "regs %d shared %d resident %d\n", nr, sm, resident);
#endif

  constexpr U edges[] = {0,           0x80000000u, 1,           0x80000001u, 0x7f800000u, 0xff800000u,
                         0x007fffffu, 0x00800000u, 0xff800011u, 0x7fffabcd,  0x3f800000u, 0xbf800000u};
  for (U j = 0; j < cases; ++j) {
#ifdef SWEEP
    const std::uint64_t salt = 0x156bc0d9e27fa004ull;
#else
    U mask = j * 37, rounds = 1 + j * 5;
#endif
    U state = 0x9e3779b9u * (j + 1);
    for (U i = 0; i < inputs; ++i) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      const U kind = i & 3u;
      src[i] = kind == 1 && (i & 64) ? edges[i / 4 % 12] : kind == 2 && (i & 64) ? edges[i / 48 % 12] : state;
#ifdef SWEEP
      if (i >= guard && i < inputs - guard) {
        const U lane = (i - guard) / 4;
        if (!kind) src[i] = (state & 0xffff0000u) | lane;
        if (kind == 3 && (i & 64)) src[i] = edges[lane / 144 % 12];
      }
#endif
    }
    for (U i = 0; i < outputs; ++i) dst[i] = 0x13572468u ^ i;
    if (std::fwrite(src, sizeof(src), 1, stdout) != 1) return 2;
#ifdef DEVICE
    GPU(cuMemcpyHtoD(in, src, sizeof(src)));
    GPU(cuMemcpyHtoD(out, dst, sizeof(dst)));
    CUdeviceptr a = in + guard * 4, b = out + guard * 4;
#ifdef SWEEP
    auto data = salt;
    void* args[] = {&a, &b, &data};
#else
    void* args[] = {&a, &b, &mask, &rounds};
#endif
    GPU(cuLaunchKernel(kernel, groups, 1, 1, width, 1, 1, dynamic, nullptr, args, nullptr));
    GPU(cuMemcpyDtoH(dst, out, sizeof(dst)));
#else
    std::ofstream log(std::string(argv[1]) + "-" + std::to_string(j) + ".json");
    namespace pt = emu::ptx_trace;
    pt::Buffers memory;
    memory.add("src", src, fault=="range"?32:sizeof(src));
    memory.add("dst", dst, sizeof(dst), fault!="write");
    auto tested = pt::program;
    if (fault == "undef") tested.op.front().site.src[0] = 5;
    pt::Arguments args(tested);
    if (fault=="size") args.add(width);
    args.add(src + guard + (fault=="align"));
    args.add(dst + guard);
#ifdef SWEEP
    args.add(salt);
#else
    args.add(mask);
    args.add(rounds);
#endif
    std::ofstream visits(std::string(argv[1]) + "-" + std::to_string(j) + ".sites");
    pt::run(log, entry, args, memory, groups, fault=="lanes"?width+1:width, TRACE_REGS, TRACE_STATIC, dynamic, "stream", &visits);
#endif
    for (U i = 0; i < outputs; ++i)
      if ((i < guard || i >= outputs - guard || (i - guard) % pitch >= active) && dst[i] != (0x13572468u ^ i))
        return 3;
    if (std::fwrite(dst, sizeof(dst), 1, stdout) != 1) return 2;
  }
#ifdef DEVICE
  GPU(cuMemFree(in));
  GPU(cuMemFree(out));
  GPU(cuModuleUnload(module));
  GPU(cuCtxSetCurrent(nullptr));
  GPU(cuDevicePrimaryCtxRelease(dev));
#endif
}
