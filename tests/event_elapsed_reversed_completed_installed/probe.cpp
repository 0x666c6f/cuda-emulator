#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

struct Output {
  std::uint32_t before;
  float milliseconds;
  std::uint32_t after;
};

static std::uint32_t bits(float value) {
  std::uint32_t result;
  static_assert(sizeof(value) == sizeof(result));
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

int main() {
  cudaStream_t stream = nullptr;
  cudaEvent_t earlier = nullptr, later = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
  check(cudaEventCreate(&earlier), "create earlier event");
  check(cudaEventCreate(&later), "create later event");
  check(cudaEventRecord(earlier, stream), "record earlier event");
  check(cudaEventSynchronize(earlier), "synchronize earlier event");
  // Keep the two timestamps apart even when the device timer has coarse resolution.
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  check(cudaEventRecord(later, stream), "record later event");
  check(cudaEventSynchronize(later), "synchronize later event");

  constexpr Output initial{0x13579bdf, 0.0f, 0x2468ace0};
  Output forward = initial, reverse = initial;
  const auto forward_status = cudaEventElapsedTime(&forward.milliseconds, earlier, later);
  const auto reverse_status = cudaEventElapsedTime(&reverse.milliseconds, later, earlier);
  const bool positive = std::isfinite(forward.milliseconds) && forward.milliseconds > 0.0f;
  const bool negative = std::isfinite(reverse.milliseconds) && reverse.milliseconds < 0.0f;
  const bool exact_negation = bits(reverse.milliseconds) == bits(-forward.milliseconds);
  std::printf("forward status=%d finite_positive=%d guards=%d\n",
              static_cast<int>(forward_status), positive,
              forward.before == initial.before && forward.after == initial.after);
  std::printf("reverse status=%d finite_negative=%d exact_negation=%d guards=%d\n",
              static_cast<int>(reverse_status), negative, exact_negation,
              reverse.before == initial.before && reverse.after == initial.after);

  check(cudaEventDestroy(later), "destroy later event");
  check(cudaEventDestroy(earlier), "destroy earlier event");
  check(cudaStreamDestroy(stream), "destroy stream");
}
