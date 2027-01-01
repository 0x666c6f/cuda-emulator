#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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

int main() {
  cudaStream_t start_stream = nullptr, stop_stream = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  void* device = nullptr;
  check(cudaStreamCreateWithFlags(&start_stream, cudaStreamNonBlocking), "create start stream");
  check(cudaStreamCreateWithFlags(&stop_stream, cudaStreamNonBlocking), "create stop stream");
  check(cudaEventCreate(&start), "create timing-enabled start");
  check(cudaEventCreate(&stop), "create timing-enabled stop");
  check(cudaMalloc(&device, 4096), "allocate device buffer");

  check(cudaMemsetAsync(device, 0x5a, 4096, start_stream), "enqueue start stream work");
  check(cudaEventRecord(start, start_stream), "record start on first stream");
  check(cudaStreamSynchronize(start_stream), "synchronize first stream");

  check(cudaMemsetAsync(device, 0xa5, 4096, stop_stream), "enqueue stop stream work");
  check(cudaEventRecord(stop, stop_stream), "record stop on second stream");
  check(cudaStreamSynchronize(stop_stream), "synchronize second stream");

  constexpr Output initial{0x13579bdf, -123.25f, 0x2468ace0};
  Output output = initial;
  const auto status = cudaEventElapsedTime(&output.milliseconds, start, stop);
  const bool valid = std::isfinite(output.milliseconds) && output.milliseconds >= 0.0f;
  std::printf("cross_stream status=%d finite_nonnegative=%d guards=%d\n",
              static_cast<int>(status), valid,
              output.before == initial.before && output.after == initial.after);

  check(cudaEventDestroy(stop), "destroy stop");
  check(cudaEventDestroy(start), "destroy start");
  check(cudaStreamDestroy(stop_stream), "destroy second stream");
  check(cudaStreamDestroy(start_stream), "destroy first stream");
  check(cudaFree(device), "free device buffer");
}
