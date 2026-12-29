#include <cuda.h>
#include <cstdint>
#include <cstdio>

namespace {

constexpr char ptx[] = ".version 8.5\n.target sm_90\n.address_size 64\n"
                       ".visible .global .u32 data = 42;\n.visible .entry entry() { ret; }\n";

void observe_module(const char* label, CUmodule module) {
  CUfunction function = nullptr;
  CUdeviceptr address = 0;
  size_t bytes = 0;
  uint32_t value = 0;
  const CUresult function_status = cuModuleGetFunction(&function, module, "entry");
  const CUresult global_status = cuModuleGetGlobal(&address, &bytes, module, "data");
  const int read_status = global_status == CUDA_SUCCESS && bytes == sizeof(value)
      ? int(cuMemcpyDtoH(&value, address, sizeof(value))) : -1;
  std::printf("%s %d %d %d %d %zu %d %u\n", label, int(function_status), !!function,
              int(global_status), !!address, bytes, read_status, unsigned(value));
}

}  // namespace

int main() {
  CUdevice device = 0;
  CUcontext owner = nullptr, other = nullptr;
  CUmodule owned = nullptr, unrelated = nullptr;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuCtxCreate(&owner, nullptr, 0, device) != CUDA_SUCCESS ||
      cuModuleLoadData(&owned, ptx) != CUDA_SUCCESS) return 1;
  observe_module("owner", owned);
  if (cuCtxCreate(&other, nullptr, 0, device) != CUDA_SUCCESS ||
      cuModuleLoadData(&unrelated, ptx) != CUDA_SUCCESS) return 2;
  observe_module("other_context", owned);
  if (cuCtxSetCurrent(owner) != CUDA_SUCCESS || cuCtxDestroy(owner) != CUDA_SUCCESS ||
      cuCtxSetCurrent(other) != CUDA_SUCCESS) return 3;
  observe_module("owner_destroyed", owned);
  observe_module("unrelated_module", unrelated);
  const int unload_stale = int(cuModuleUnload(owned));
  const int unload_unrelated = int(cuModuleUnload(unrelated));
  std::printf("unload %d %d\n", unload_stale, unload_unrelated);
  return cuCtxDestroy(other) == CUDA_SUCCESS ? 0 : 4;
}
