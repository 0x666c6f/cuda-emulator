#include <cuda.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct Guarded {
    std::uint64_t before = 0xa935e0c3f1972468ULL;
    CUlaunchAttributeValue value{};
    std::uint64_t after = 0x1829db537ef1cc02ULL;
};

constexpr auto kPolicy = CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY;

bool current_is(CUcontext expected) {
    CUcontext actual{};
    return cuCtxGetCurrent(&actual) == CUDA_SUCCESS && actual == expected;
}

bool set_policy(CUstream stream, CUsynchronizationPolicy policy) {
    CUlaunchAttributeValue value{};
    value.syncPolicy = policy;
    return cuStreamSetAttribute(stream, kPolicy, &value) == CUDA_SUCCESS;
}

void record(const char* label, CUstream stream, unsigned char sentinel) {
    Guarded result{};
    std::array<unsigned char, sizeof(result.value)> bytes{};
    bytes.fill(sentinel);
    std::memcpy(&result.value, bytes.data(), bytes.size());
    const auto status = cuStreamGetAttribute(stream, kPolicy, &result.value);
    const bool untouched = std::memcmp(&result.value, bytes.data(), bytes.size()) == 0;
    const bool guards = result.before == 0xa935e0c3f1972468ULL &&
                        result.after == 0x1829db537ef1cc02ULL;
    std::printf("%s seed=%02x status=%d untouched=%d guards=%d",
                label, unsigned(sentinel), int(status), untouched, guards);
    if (status == CUDA_SUCCESS) {
        int raw{};
        static_assert(sizeof(raw) == sizeof(result.value.syncPolicy));
        std::memcpy(&raw, &result.value.syncPolicy, sizeof(raw));
        std::printf(" policy=%d", raw);
    }
    std::puts("");
}

int main() {
    CUdevice device{};
    CUcontext owner{}, other{};
    CUstream first{}, second{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuCtxCreate(&owner, nullptr, 0, device) != CUDA_SUCCESS || !current_is(owner) ||
        cuStreamCreate(&first, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        !set_policy(first, CU_SYNC_POLICY_YIELD)) return 2;

    record("owner-before", first, 0xa5);
    if (cuCtxCreate(&other, nullptr, 0, device) != CUDA_SUCCESS || owner == other ||
        !current_is(other) || cuStreamCreate(&second, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        first == second || !set_policy(second, CU_SYNC_POLICY_SPIN)) return 3;

    record("current-context-control", second, 0xa5);
    record("live-foreign-stream", first, 0xa5);
    record("live-foreign-stream", first, 0x5a);
    if (!current_is(other) || cuStreamDestroy(second) != CUDA_SUCCESS ||
        cuCtxDestroy(other) != CUDA_SUCCESS || cuCtxSetCurrent(owner) != CUDA_SUCCESS ||
        !current_is(owner)) return 4;

    record("owner-after", first, 0x5a);
    return cuStreamDestroy(first) == CUDA_SUCCESS && cuCtxDestroy(owner) == CUDA_SUCCESS ? 0 : 5;
}
