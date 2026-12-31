#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if !defined(PROBE_SETUP_ONLY)
using GetParamInfo = cudaError_t (CUDARTAPI *)(const void*, std::size_t, std::size_t*, std::size_t*);
static_assert(std::is_same_v<decltype(static_cast<GetParamInfo>(&cudaFuncGetParamInfo)), GetParamInfo>);

struct ParamOutput {
  std::size_t before;
  std::size_t offset;
  std::size_t between;
  std::size_t size;
  std::size_t after;
};

static void measure(cudaKernel_t kernel, std::size_t index) {
  constexpr ParamOutput initial{0x13579bdf, 999, 0xabcdef01, 999, 0x2468ace0};
  ParamOutput out = initial;
  const auto status = cudaFuncGetParamInfo(static_cast<const void*>(kernel), index, &out.offset, &out.size);
  const bool guards = out.before == initial.before && out.between == initial.between &&
                      out.after == initial.after;
  std::printf("index=%zu status=%d offset=%zu size=%zu guards=%d\n",
              index, static_cast<int>(status), out.offset, out.size, guards);
}
#endif

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

int main() {
  const char ptx[] = R"ptx(
.version 8.8
.target sm_121
.address_size 64
.visible .entry k_alpha(
    .param .u64 p_ptr,
    .param .u32 p_len,
    .param .u8 p_flag,
    .param .u64 p_out
) { ret; }
)ptx";
  cudaLibrary_t library = nullptr;
  cudaKernel_t kernel = nullptr;
  check(cudaSetDevice(0), "select device");
  check(cudaLibraryLoadData(&library, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0), "load PTX");
  check(cudaLibraryGetKernel(&kernel, library, "k_alpha"), "get k_alpha");
  if (!kernel) {
    std::fprintf(stderr, "expected a live kernel handle\n");
    return 2;
  }
#if !defined(PROBE_SETUP_ONLY)
  for (std::size_t index = 0; index <= 4; ++index) measure(kernel, index);
#endif
  check(cudaLibraryUnload(library), "unload PTX library");
  std::puts("library_setup_and_unload=0 live_kernel=1");
}
