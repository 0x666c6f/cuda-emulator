// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

static CUresult CUDAAPI skip_green_output(CUstream stream, CUcontext* ctx, CUgreenCtx*) {
  return cuStreamGetCtx_v2(stream, ctx, nullptr);
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("STREAM_CONTEXT_MUTATION");
  if (mutation && std::strcmp(symbol, "cuStreamGetCtx") == 0 && version >= 12050 &&
      flags != CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
    if (std::strcmp(mutation, "legacy-abi") == 0) {
      version = 12049;
    } else if (std::strcmp(mutation, "skip-green-output") == 0) {
      const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
      if (*function) *function = reinterpret_cast<void*>(&skip_green_output);
      return status;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
