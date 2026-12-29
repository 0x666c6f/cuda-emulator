#include <cuda.h>
#include <cstdio>

namespace {
constexpr char kPtx[] =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .global .u32 data = 42;\n"
    ".visible .entry entry() { ret; }\n";

struct Instance {
  CUmodule module = nullptr;
  CUkernel kernel = nullptr;
  CUfunction function = nullptr;
  CUdeviceptr global = 0;
  unsigned int value = 0;
};

bool load_instance(CUlibrary library, Instance& out) {
  if (cuLibraryGetModule(&out.module, library) != CUDA_SUCCESS ||
      cuLibraryGetKernel(&out.kernel, library, "entry") != CUDA_SUCCESS ||
      cuKernelGetFunction(&out.function, out.kernel) != CUDA_SUCCESS ||
      cuLibraryGetGlobal(&out.global, nullptr, library, "data") != CUDA_SUCCESS ||
      cuMemcpyDtoH(&out.value, out.global, sizeof(out.value)) != CUDA_SUCCESS) {
    return false;
  }
  CUfunction by_module = nullptr;
  return cuModuleGetFunction(&by_module, out.module, "entry") == CUDA_SUCCESS &&
         by_module == out.function;
}
}  // namespace

int main() {
  CUdevice device = 0;
  CUlibrary library = nullptr;
  CUcontext current = nullptr;
  CUkernel kernel_no_ctx = nullptr;
  CUmodule scratch_mod = nullptr;

  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuLibraryLoadData(&library, kPtx, nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS) {
    return 1;
  }
  const int r_kern_no_ctx = int(cuLibraryGetKernel(&kernel_no_ctx, library, "entry"));
  const int r_mod_no_ctx = int(cuLibraryGetModule(&scratch_mod, library));
  std::printf("no_context_after_load %d %d %d\n", !current, r_kern_no_ctx, r_mod_no_ctx);

  CUcontext first = nullptr, second = nullptr, third = nullptr, primary = nullptr;
  Instance a, b, a_again, b_after_destroy, c;
  const unsigned int new_value = 61;

  if (cuCtxCreate(&first, nullptr, 0, device) != CUDA_SUCCESS ||
      !load_instance(library, a) ||
      cuMemcpyHtoD(a.global, &new_value, sizeof(new_value)) != CUDA_SUCCESS ||
      cuCtxCreate(&second, nullptr, 0, device) != CUDA_SUCCESS ||
      !load_instance(library, b)) {
    return 2;
  }
  std::printf("same_module_kernel_function_global %d %d %d %d\n",
              a.module == b.module, a.kernel == b.kernel, a.function == b.function,
              a.global == b.global);

  const int r_unload_lib_mod = int(cuModuleUnload(b.module));
  std::printf("unload_library_module %d\n", r_unload_lib_mod);

  if (cuCtxSetCurrent(first) != CUDA_SUCCESS || !load_instance(library, a_again) ||
      cuCtxDestroy(first) != CUDA_SUCCESS || cuCtxSetCurrent(second) != CUDA_SUCCESS ||
      !load_instance(library, b_after_destroy)) {
    return 3;
  }
  CUfunction stale_a_func = nullptr;
  const int r_stale_a = int(cuModuleGetFunction(&stale_a_func, a.module, "entry"));
  std::printf("data_first_second_first_again_second_after_destroy %u %u %u %u\n",
              a.value, b.value, a_again.value, b_after_destroy.value);
  std::printf("second_retains_module_function_global_stale_first %d %d %d %d\n",
              b.module == b_after_destroy.module, b.function == b_after_destroy.function,
              b.global == b_after_destroy.global, r_stale_a);

  constexpr auto kAttr = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
  int before = -1, second_after = -1, third_after = -1, device_wide = -1;
  if (cuFuncGetAttribute(&before, kAttr, b.function) != CUDA_SUCCESS ||
      cuKernelSetAttribute(kAttr, 65536, b.kernel, device) != CUDA_SUCCESS ||
      cuFuncSetAttribute(b.function, kAttr, 73728) != CUDA_SUCCESS ||
      cuKernelSetAttribute(kAttr, 81920, b.kernel, device) != CUDA_SUCCESS ||
      cuFuncGetAttribute(&second_after, kAttr, b.function) != CUDA_SUCCESS ||
      cuCtxCreate(&third, nullptr, 0, device) != CUDA_SUCCESS ||
      !load_instance(library, c) ||
      cuFuncGetAttribute(&third_after, kAttr, c.function) != CUDA_SUCCESS ||
      cuKernelGetAttribute(&device_wide, kAttr, c.kernel, device) != CUDA_SUCCESS) {
    return 4;
  }
  std::printf("smem_before_override_second_new_third_device %d %d %d %d\n",
              before, second_after, third_after, device_wide);

  CUmodule primary_mod = nullptr, second_after_reset = nullptr;
  if (cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(primary) != CUDA_SUCCESS ||
      cuLibraryGetModule(&primary_mod, library) != CUDA_SUCCESS ||
      cuCtxSetCurrent(second) != CUDA_SUCCESS) {
    return 5;
  }
  const int r_reset = int(cuDevicePrimaryCtxReset(device));
  const int r_query_second = int(cuLibraryGetModule(&second_after_reset, library));
  CUfunction second_fn = nullptr, primary_fn = nullptr;
  const int r_second_fn = int(cuModuleGetFunction(&second_fn, b.module, "entry"));
  const int r_primary_fn = int(cuModuleGetFunction(&primary_fn, primary_mod, "entry"));
  unsigned int second_val_after_reset = 0;
  const int r_second_val = int(cuMemcpyDtoH(&second_val_after_reset, b.global, sizeof(second_val_after_reset)));
  std::printf("primary_reset %d %d %d %d %d %d %u\n",
              r_reset, r_query_second, b.module == second_after_reset,
              r_second_fn, r_primary_fn, r_second_val, second_val_after_reset);

  const int r_unset = int(cuCtxSetCurrent(nullptr));
  const int r_unload = int(cuLibraryUnload(library));
  const int r_destroy_third = int(cuCtxDestroy(third));
  const int r_destroy_second = int(cuCtxDestroy(second));
  std::printf("unload_without_current_context %d %d %d %d\n",
              r_unset, r_unload, r_destroy_third, r_destroy_second);
  return 0;
}
