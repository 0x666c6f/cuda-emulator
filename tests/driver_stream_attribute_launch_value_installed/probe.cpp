#include <cuda.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct GuardedAttribute {
  std::uint64_t before = 0xa935e0c3f1972468ULL;
  CUlaunchAttributeValue value{};
  std::uint64_t after = 0x1829db537ef1cc02ULL;
  bool guarded() const {
    return before == 0xa935e0c3f1972468ULL && after == 0x1829db537ef1cc02ULL;
  }
};

int main() {
  CUdevice device{};
  CUcontext context{};
  CUstream stream{};
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
      cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
      cuCtxSetCurrent(context) != CUDA_SUCCESS ||
      cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
    return 2;
  }

  constexpr auto selector = CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY;
  CUlaunchAttribute attribute{};
  attribute.id = selector;
  attribute.value.syncPolicy = CU_SYNC_POLICY_YIELD;
  GuardedAttribute before{};
  const auto initial = cuStreamGetAttribute(stream, selector, &before.value);
  const auto set = cuStreamSetAttribute(stream, attribute.id, &attribute.value);
  GuardedAttribute current{};
  const auto get = cuStreamGetAttribute(stream, selector, &current.value);
  // Keep the raw initial value even if it is outside the public policy enum.
  int initial_policy = 0;
  static_assert(sizeof(initial_policy) == sizeof(before.value.syncPolicy));
  std::memcpy(&initial_policy, &before.value.syncPolicy, sizeof(initial_policy));
  std::printf("initial=%d,%d set=%d get=%d,%d guards=%d\n",
              int(initial), initial_policy, int(set), int(get),
              int(current.value.syncPolicy), before.guarded() && current.guarded());
  for (int seed : {0xa5, 0x5a}) {
    GuardedAttribute rejected{};
    std::array<unsigned char, sizeof(rejected.value)> bytes{};
    bytes.fill(static_cast<unsigned char>(seed));
    std::memcpy(&rejected.value, bytes.data(), bytes.size());
    const auto invalid_get = cuStreamGetAttribute(stream, CU_LAUNCH_ATTRIBUTE_COOPERATIVE, &rejected.value);
    std::printf("unsupported_get=%d seed=%02x untouched=%d guards=%d\n",
                int(invalid_get), seed,
                std::memcmp(&rejected.value, bytes.data(), bytes.size()) == 0, rejected.guarded());
  }

  attribute.value.syncPolicy = static_cast<CUsynchronizationPolicy>(0);
  const auto invalid_set = cuStreamSetAttribute(stream, selector, &attribute.value);
  GuardedAttribute after{};
  const auto reread = cuStreamGetAttribute(stream, selector, &after.value);
  std::printf("invalid_set=%d reread=%d,%d guards=%d\n",
              int(invalid_set), int(reread), int(after.value.syncPolicy), after.guarded());

  return cuStreamDestroy(stream) == CUDA_SUCCESS && cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS ? 0 : 3;
}
