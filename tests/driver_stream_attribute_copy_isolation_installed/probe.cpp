#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct GuardedPolicy {
    std::uint64_t before = 0xa935e0c3f1972468ULL;
    CUlaunchAttributeValue value;
    std::uint64_t after = 0x1829db537ef1cc02ULL;
};

constexpr auto kPolicy = CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY;

void set_policy(const char* label, CUstream stream, CUsynchronizationPolicy policy) {
    CUlaunchAttributeValue value{};
    value.syncPolicy = policy;
    std::printf("%s status=%d\n", label, int(cuStreamSetAttribute(stream, kPolicy, &value)));
}

void get_policy(const char* label, CUstream stream, unsigned char seed) {
    GuardedPolicy observed;
    std::memset(&observed.value, seed, sizeof(observed.value));
    const auto status = cuStreamGetAttribute(stream, kPolicy, &observed.value);
    std::printf("%s status=%d guards=%d,%d", label, int(status),
                observed.before == 0xa935e0c3f1972468ULL,
                observed.after == 0x1829db537ef1cc02ULL);
    if (status == CUDA_SUCCESS) {
        int raw{};
        static_assert(sizeof(raw) == sizeof(observed.value.syncPolicy));
        std::memcpy(&raw, &observed.value.syncPolicy, sizeof(raw));
        std::printf(" policy=%d", raw);
    }
    std::puts("");
}

int main() {
    CUdevice device{};
    CUcontext context{}, current{};
    CUstream source{}, destination{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuCtxCreate(&context, nullptr, 0, device) != CUDA_SUCCESS ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context ||
        cuStreamCreate(&source, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuStreamCreate(&destination, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        source == destination) return 2;

    set_policy("set-source-yield", source, CU_SYNC_POLICY_YIELD);
    set_policy("set-destination-spin", destination, CU_SYNC_POLICY_SPIN);
    get_policy("source-before-copy", source, 0xa5);
    get_policy("destination-before-copy", destination, 0x5a);
    std::printf("copy status=%d\n", int(cuStreamCopyAttributes(destination, source)));
    get_policy("destination-after-copy", destination, 0xa5);
    get_policy("source-after-copy", source, 0x5a);
    set_policy("reset-destination-spin", destination, CU_SYNC_POLICY_SPIN);
    get_policy("destination-after-reset", destination, 0x5a);
    get_policy("source-after-reset", source, 0xa5);

    return cuStreamDestroy(destination) == CUDA_SUCCESS &&
           cuStreamDestroy(source) == CUDA_SUCCESS &&
           cuCtxDestroy(context) == CUDA_SUCCESS ? 0 : 3;
}
