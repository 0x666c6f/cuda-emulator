#include <cuda_runtime_api.h>
#include <cstdio>

constexpr char one[] = R"ptx(.version 8.8
.target sm_121
.address_size 64
.visible .entry k_a() { ret; }
)ptx";
constexpr char two[] = R"ptx(.version 8.8
.target sm_121
.address_size 64
.visible .entry k_b() { ret; }
.visible .entry k_c() { ret; }
)ptx";

using Enumerate = cudaError_t (CUDARTAPI *)(cudaKernel_t*, unsigned int, cudaLibrary_t);
constexpr auto enumerate = static_cast<Enumerate>(&cudaLibraryEnumerateKernels);

bool check(const char* label, cudaLibrary_t library, unsigned capacity,
           cudaKernel_t sentinel, cudaKernel_t first, cudaKernel_t second,
           unsigned written, cudaError_t expectedStatus) {
    cudaKernel_t slots[] = {sentinel, sentinel, sentinel, sentinel, sentinel, sentinel};
    const auto status = enumerate(slots + 1, capacity, library);
    bool members = true;
    for (unsigned i = 0; i < written; ++i) {
        const auto handle = slots[i + 1];
        members &= handle == first || (second && handle == second);
    }
    if (written == 2) members &= slots[1] != slots[2];
    bool preserved = slots[0] == sentinel;
    for (unsigned i = written + 1; i < 6; ++i) preserved &= slots[i] == sentinel;
    std::printf("%s status=%d members=%d untouched=%d\n", label, status, members, preserved);
    return status == expectedStatus && members && preserved;
}

int main() {
    cudaLibrary_t a = nullptr, b = nullptr;
    cudaKernel_t ka = nullptr, kb = nullptr, kc = nullptr;
    if (cudaSetDevice(0) != cudaSuccess ||
        cudaLibraryLoadData(&a, one, nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess ||
        cudaLibraryLoadData(&b, two, nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess ||
        !a || !b || a == b ||
        cudaLibraryGetKernel(&ka, a, "k_a") != cudaSuccess ||
        cudaLibraryGetKernel(&kb, b, "k_b") != cudaSuccess ||
        cudaLibraryGetKernel(&kc, b, "k_c") != cudaSuccess ||
        !ka || !kb || !kc || ka == kb || ka == kc || kb == kc) return 2;

    bool ok = check("one/4", a, 4, kb, ka, nullptr, 1, cudaSuccess);
    ok &= check("two/4", b, 4, ka, kb, kc, 2, cudaSuccess);
    ok &= check("two/2", b, 2, ka, kb, kc, 2, cudaSuccess);
    ok &= check("two/1", b, 1, ka, kb, kc, 1, cudaSuccess);
    ok &= check("two/0", b, 0, ka, kb, kc, 0, cudaSuccess);
    ok &= check("null/2", nullptr, 2, ka, kb, kc, 0, cudaErrorInvalidResourceHandle);
    const auto nullOutput = enumerate(nullptr, 1, b);
    std::printf("null output status=%d\n", nullOutput);
    const auto unloadA = cudaLibraryUnload(a);
    const auto unloadB = cudaLibraryUnload(b);
    std::printf("unload statuses=%d,%d\n", unloadA, unloadB);
    return !(ok && nullOutput == cudaErrorInvalidValue &&
             unloadA == cudaSuccess && unloadB == cudaSuccess);
}
