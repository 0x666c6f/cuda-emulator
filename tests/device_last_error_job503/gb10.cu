// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_device_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <type_traits>

struct Snapshot {
  cudaError_t first_peek, repeated_peek, first_get, after_get, second_get;
};

struct Observation {
  Snapshot before, after;
  int child_runs, child_result;
};

__device__ void read_errors(Snapshot &result) {
  static_assert(std::is_same_v<decltype(cudaPeekAtLastError()), cudaError_t>);
  static_assert(std::is_same_v<decltype(cudaGetLastError()), cudaError_t>);
  result.first_peek = cudaPeekAtLastError();
  result.repeated_peek = cudaPeekAtLastError();
  result.first_get = cudaGetLastError();
  result.after_get = cudaPeekAtLastError();
  result.second_get = cudaGetLastError();
}

__global__ void child(Observation *result, int value) {
  ++result->child_runs;
  result->child_result = value;
}

enum class Scenario { idle, default_child, independent_child };

__global__ void observe_last_error(Observation *result, Scenario scenario, int value) {
  read_errors(result->before);
  if (scenario == Scenario::default_child) child<<<1, 1>>>(result, value);
  if (scenario == Scenario::independent_child)
    child<<<1, 1, 0, cudaStreamFireAndForget>>>(result, value);
  read_errors(result->after);
}

static void require(cudaError_t status, const char *action) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s returned %d\n", action, int(status));
  std::exit(2);
}

static void print_reads(const char *scenario, const char *phase, const Snapshot &result) {
  std::printf("%s\t%s\t%d\t%d\t%d\t%d\t%d\n", scenario, phase, int(result.first_peek),
              int(result.repeated_peek), int(result.first_get), int(result.after_get),
              int(result.second_get));
}

int main(int argc, char **argv) {
  if (argc != 2) return 3;
  auto *host = std::fopen(argv[1], "w");
  if (!host) return 3;
  cudaDeviceProp property{};
  require(cudaGetDeviceProperties(&property, 0), "device properties");
  if (property.major != 12 || property.minor != 1) return 4;
  Observation *device_output = nullptr;
  require(cudaMalloc(&device_output, sizeof(Observation)), "allocate observation");
  std::puts("scenario\tphase\tpeek_1\tpeek_2\tget_1\tpeek_after_get\tget_2");
  std::fprintf(host, "scenario\tpeek_1\tpeek_2\tget_1\tpeek_after_get\tget_2\tsynchronize\tcopy\n");
  struct Test { Scenario scenario; const char *label; int value; };
  for (const Test test : {Test{Scenario::idle, "idle", -99},
                          Test{Scenario::default_child, "default-child", 42},
                          Test{Scenario::independent_child, "fire-and-forget-child", 73}}) {
    Observation observation{};
    observation.child_result = -99;
    require(cudaMemcpy(device_output, &observation, sizeof observation, cudaMemcpyHostToDevice),
            "reset observation");
    observe_last_error<<<1, 1>>>(device_output, test.scenario, test.value);
    const auto peek1 = cudaPeekAtLastError();
    const auto peek2 = cudaPeekAtLastError();
    const auto get1 = cudaGetLastError();
    const auto peek_after = cudaPeekAtLastError();
    const auto get2 = cudaGetLastError();
    const auto sync = cudaDeviceSynchronize();
    const auto copy = cudaMemcpy(&observation, device_output, sizeof observation, cudaMemcpyDeviceToHost);
    std::fprintf(host, "%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", test.label, int(peek1), int(peek2), int(get1),
                 int(peek_after), int(get2), int(sync), int(copy));
    require(sync, "synchronize parent and child");
    require(copy, "copy observation");
    print_reads(test.label, "before", observation.before);
    print_reads(test.label, "after", observation.after);
    std::printf("child-output\t%s\t%d\t%d\n", test.label, observation.child_runs, observation.child_result);
  }
  require(cudaFree(device_output), "free observation");
  return std::fclose(host) == 0 ? 0 : 5;
}
