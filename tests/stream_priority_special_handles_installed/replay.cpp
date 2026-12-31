// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <cstdio>

namespace {
struct Result {
  cudaError_t status = cudaErrorUnknown;
  int values[3] = {173, 913, 257};
};

struct CallbackResults {
  Result legacy;
  Result per_thread;
};

void query(cudaStream_t stream, Result& output) {
  output.status = cudaStreamGetPriority(stream, &output.values[1]);
}

void CUDART_CB callback(void* data) {
  auto& results = *static_cast<CallbackResults*>(data);
  query(cudaStreamLegacy, results.legacy);
  query(cudaStreamPerThread, results.per_thread);
}

void print(const char* label, const Result& result) {
  std::printf("%s %d %d %d %d\n", label, int(result.status),
              result.values[0], result.values[1], result.values[2]);
}
}  // namespace

int main() {
  Result legacy;
  Result per_thread;
  query(cudaStreamLegacy, legacy);
  query(cudaStreamPerThread, per_thread);
  print("legacy", legacy);
  print("per-thread", per_thread);
  std::printf("legacy-null-output %d\n", int(cudaStreamGetPriority(cudaStreamLegacy, nullptr)));
  std::printf("per-thread-null-output %d\n", int(cudaStreamGetPriority(cudaStreamPerThread, nullptr)));

  cudaStream_t stream = nullptr;
  CallbackResults refused;
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaLaunchHostFunc(stream, callback, &refused) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaStreamDestroy(stream) != cudaSuccess) {
    std::fputs("Could not run and synchronize the host callback\n", stderr);
    return 2;
  }
  print("legacy-callback", refused.legacy);
  print("per-thread-callback", refused.per_thread);
}
