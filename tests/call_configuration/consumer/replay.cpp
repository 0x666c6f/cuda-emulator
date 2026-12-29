// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <thread>
#include <cuda_runtime.h>
#include "abi.inc"

static void push(const char *label, unsigned tag, bool invalid = false) {
  const unsigned status = __cudaPushCallConfiguration(
      {invalid ? 0u : tag, 2, 3}, {32, 1, 1}, 100 + tag,
      tag % 2 ? cudaStreamPerThread : nullptr);
  std::printf("%s push %u\n", label, status);
}

static void pop(const char *label) {
  dim3 grid{91, 92, 93}, block{94, 95, 96};
  size_t bytes = 97;
  cudaStream_t stream = cudaStreamLegacy;
  const auto status = __cudaPopCallConfiguration(&grid, &block, &bytes, &stream);
  const char *stream_name = stream == nullptr ? "default" : stream == cudaStreamPerThread
      ? "per-thread" : stream == cudaStreamLegacy ? "legacy" : "other";
  std::printf("%s pop %d %u,%u,%u %u,%u,%u %zu %s\n", label, int(status),
              grid.x, grid.y, grid.z, block.x, block.y, block.z, bytes, stream_name);
}

int main() {
  push("A.outer", 4);
  push("A.inner", 5);
  std::thread b([] {
    pop("B.initial");
    push("B.frame", 7);
    pop("B.top");
    pop("B.empty");
  });
  b.join();
  pop("A.top");
  pop("A.next");
  pop("A.empty");
  push("A.zero-grid", 8, true);
  pop("A.zero-grid");
  pop("A.final");

  if (__cudaPushCallConfiguration({4, 2, 3}) != cudaSuccess) return 1;
  dim3 grid{91, 92, 93}, block{94, 95, 96};
  size_t shared = 97;
  cudaStream_t stream = cudaStreamLegacy;
  if (__cudaPopCallConfiguration(&grid, &block, &shared, &stream) != cudaSuccess ||
      grid.x != 4 || grid.y != 2 || grid.z != 3 ||
      block.x != 1 || block.y != 1 || block.z != 1 ||
      shared != 0 || stream != nullptr) return 2;
}
