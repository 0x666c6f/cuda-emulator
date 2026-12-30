#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

constexpr auto kPolicy = CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY;
constexpr std::uint64_t kBefore = 0xa935e0c3f1972468ULL;
constexpr std::uint64_t kAfter = 0x1829db537ef1cc02ULL;

template<class T>
struct Guarded {
    std::uint64_t before = kBefore;
    T value;
    std::uint64_t after = kAfter;
};

struct GuardedPriority {
    std::uint32_t before = 0xf1972468U;
    int value;
    std::uint32_t after = 0x7ef1cc02U;
};
static_assert(offsetof(GuardedPriority, after) == offsetof(GuardedPriority, value) + sizeof(int));

void set_policy(const char* label, CUstream stream, CUsynchronizationPolicy policy) {
    CUlaunchAttributeValue value{};
    value.syncPolicy = policy;
    std::printf("%s status=%d\n", label, int(cuStreamSetAttribute(stream, kPolicy, &value)));
}

void read(const char* label, CUstream stream) {
    Guarded<CUlaunchAttributeValue> policy;
    GuardedPriority priority;
    std::memset(&policy.value, 0xa5, sizeof(policy.value));
    priority.value = 123456;
    const auto policy_status = cuStreamGetAttribute(stream, kPolicy, &policy.value);
    const auto priority_status = cuStreamGetPriority(stream, &priority.value);
    std::printf("%s policy-status=%d priority-status=%d policy-guards=%d,%d priority-guards=%d,%d",
                label, int(policy_status), int(priority_status),
                policy.before == kBefore, policy.after == kAfter,
                priority.before == 0xf1972468U, priority.after == 0x7ef1cc02U);
    if (policy_status == CUDA_SUCCESS) {
        int raw{};
        static_assert(sizeof(raw) == sizeof(policy.value.syncPolicy));
        std::memcpy(&raw, &policy.value.syncPolicy, sizeof(raw));
        std::printf(" policy=%d", raw);
    }
    std::printf(" priority=%d\n", priority.value);
}

int main() {
    CUdevice device{};
    CUcontext context{}, current{};
    CUstream stream{};
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuCtxCreate(&context, nullptr, 0, device) != CUDA_SUCCESS ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != context) return 2;

    const auto created = cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, -2);
    std::printf("create status=%d\n", int(created));
    if (created != CUDA_SUCCESS || !stream) return 3;
    set_policy("set-yield", stream, CU_SYNC_POLICY_YIELD);
    read("before-self-copy", stream);
    std::printf("self-copy status=%d\n", int(cuStreamCopyAttributes(stream, stream)));
    read("after-self-copy", stream);

    return cuStreamDestroy(stream) == CUDA_SUCCESS &&
           cuCtxDestroy(context) == CUDA_SUCCESS ? 0 : 4;
}
