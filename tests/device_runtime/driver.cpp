// SPDX-License-Identifier: Apache-2.0
// kernels.h as a module of the driver: driver FILE, where FILE is module.ptx, or what CUDA linked of it
#include <cuda.h>

#include <fstream>
#include <iterator>
#include <vector>

#include "host.h"

#define DO(x) do { if (const int e = (x)) { printf("%s: %d\n", #x, e); exit(1); } } while (0)

static CUmodule module;
static CUdeviceptr room;
static void* record;
static int failed;

static void launch(const char* name, int part) {
  CUfunction kernel;
  DO(cuModuleGetFunction(&kernel, module, name));
  void* of_work[] = {&record, &room, &part};
  void* of_others[] = {&record, &part};
  failed = cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, strcmp(name, "work") ? of_others : of_work, nullptr);
  if (!failed) failed = cuCtxSynchronize();
}

int main(int count, char** words) {
  CUdevice device;
  CUcontext context;
  DO(cuInit(0));
  DO(cuDeviceGet(&device, 0));
  DO(cuDevicePrimaryCtxRetain(&context, device));
  DO(cuCtxSetCurrent(context));
  std::ifstream file(words[1], std::ios::binary);
  std::vector<char> image{std::istreambuf_iterator<char>(file), {}};
  image.push_back(0);
  DO(cuModuleLoadData(&module, image.data()));
  CUdeviceptr shared;
  DO(cuMemAllocManaged(&shared, sizeof(Record), CU_MEM_ATTACH_GLOBAL));
  record = reinterpret_cast<void*>(shared);
  DO(cuMemAlloc(&room, ROOM));
  const Host host{static_cast<Record*>(record), launch, [] { return failed; }, [](const unsigned char* from) { DO(cuMemcpyHtoD(room, from, ROOM)); }, [](unsigned char* to) { DO(cuMemcpyDtoH(to, room, ROOM)); }};
  run_all(host, count > 2 ? atoi(words[2]) : -1);
}
