// SPDX-License-Identifier: Apache-2.0
// Loads one PTX module with the driver API, runs kernel k on one thread, prints the result word and the error codes.
#include <cuda.h>
#include <cstdio>
#include <fstream>
#include <sstream>
int main(int argc, char** argv) {
  std::ifstream f(argv[1], std::ios::binary); std::stringstream s; s << f.rdbuf(); std::string ptx = s.str();
  CUdevice d; CUcontext c; CUmodule m; CUfunction k; CUdeviceptr o;
  cuInit(0); cuDeviceGet(&d, 0); cuCtxCreate(&c, nullptr, 0, d);
  CUresult load = cuModuleLoadData(&m, ptx.c_str());
  if (load) { printf("%s: load %d\n", argv[1], load); return 0; }
  cuModuleGetFunction(&k, m, "k"); cuMemAlloc(&o, 64); cuMemsetD32(o, 0xdeadbeef, 16);
  void* args[] = {&o};
  CUresult launch = cuLaunchKernel(k, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr);
  CUresult sync = cuCtxSynchronize();
  unsigned v = 0; CUresult copy = cuMemcpyDtoH(&v, o, 4);
  const char* name = nullptr; cuGetErrorName(sync, &name);
  printf("%s: launch %d sync %d (%s) copy %d word %08x\n", argv[1], launch, sync, name ? name : "?", copy, v);
}
