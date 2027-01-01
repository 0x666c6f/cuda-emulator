#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if !defined(PROBE_SETUP_ONLY)
using GetName = cudaError_t (CUDARTAPI *)(const char**, const void*);
static_assert(std::is_same_v<decltype(static_cast<GetName>(&cudaFuncGetName)), GetName>);

struct NameOutput {
  std::size_t before;
  const char* name;
  std::size_t after;
};

static void measure(const char* label, cudaKernel_t kernel) {
  constexpr NameOutput initial{0x13579bdf, "unset", 0x2468ace0};
  NameOutput out = initial;
  const auto status = cudaFuncGetName(&out.name, static_cast<const void*>(kernel));
  const char* reported = status == cudaSuccess && out.name ? out.name : "unavailable";
  std::printf("%s status=%d name=%s guards=%d\n", label, static_cast<int>(status), reported,
              out.before == initial.before && out.after == initial.after);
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
.visible .entry k_alpha() { ret; }
.visible .entry k_beta(.param .u32 value) { ret; }
)ptx";
  cudaLibrary_t library = nullptr;
  cudaKernel_t alpha = nullptr, beta = nullptr;
  check(cudaSetDevice(0), "select device");
  check(cudaLibraryLoadData(&library, ptx, nullptr, nullptr, 0, nullptr, nullptr, 0), "load PTX");
  check(cudaLibraryGetKernel(&alpha, library, "k_alpha"), "get k_alpha");
  check(cudaLibraryGetKernel(&beta, library, "k_beta"), "get k_beta");
  if (!alpha || !beta || alpha == beta) {
    std::fprintf(stderr, "expected two distinct live kernel handles\n");
    return 2;
  }
#if !defined(PROBE_SETUP_ONLY)
  measure("alpha", alpha);
  measure("beta", beta);
#endif
  check(cudaLibraryUnload(library), "unload PTX library");
  std::puts("library_setup_and_unload=0 distinct_kernels=1");
}
