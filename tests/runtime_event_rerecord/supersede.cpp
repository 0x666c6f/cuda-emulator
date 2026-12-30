#include <cuda_runtime_api.h>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <thread>

struct Gate {
  std::promise<void> entered;
  std::promise<void> release;
};

static void CUDART_CB hold(void* data) {
  auto& gate = *static_cast<Gate*>(data);
  gate.entered.set_value();
  gate.release.get_future().wait();
}

static void check(cudaError_t actual, cudaError_t expected, const char* message) {
  if (actual == expected) return;
  std::fprintf(stderr, "%s returned %d, expected %d\n", message, actual, expected);
  std::exit(2);
}

int main() {
  cudaStream_t older = nullptr, newer = nullptr, empty = nullptr;
  cudaEvent_t event = nullptr;
  check(cudaStreamCreateWithFlags(&older, cudaStreamNonBlocking), cudaSuccess, "create older stream");
  check(cudaStreamCreateWithFlags(&newer, cudaStreamNonBlocking), cudaSuccess, "create newer stream");
  check(cudaStreamCreateWithFlags(&empty, cudaStreamNonBlocking), cudaSuccess, "create empty stream");
  check(cudaEventCreate(&event), cudaSuccess, "create event");

  Gate before, after;
  std::thread first([&] { check(cudaLaunchHostFunc(older, hold, &before), cudaSuccess, "older callback"); });
  before.entered.get_future().wait();
  check(cudaEventRecord(event, older), cudaSuccess, "record behind older callback");
  check(cudaEventQuery(event), cudaErrorNotReady, "query older recording");
  check(cudaEventRecord(event, empty), cudaSuccess, "replace pending with immediate recording");
  check(cudaEventQuery(event), cudaSuccess, "superseded callback cannot block the replacement");

  std::thread second([&] { check(cudaLaunchHostFunc(newer, hold, &after), cudaSuccess, "newer callback"); });
  after.entered.get_future().wait();
  check(cudaEventRecord(event, newer), cudaSuccess, "replace with pending newer recording");
  check(cudaEventRecordWithFlags(event, empty, 0x80000000u), cudaErrorInvalidValue, "reject invalid record");
  before.release.set_value();
  first.join();
  check(cudaEventQuery(event), cudaErrorNotReady, "older completion cannot retire newer recording");

  after.release.set_value();
  check(cudaEventSynchronize(event), cudaSuccess, "wait for current recording");
  check(cudaEventQuery(event), cudaSuccess, "query current completed recording");
  second.join();
  check(cudaEventDestroy(event), cudaSuccess, "destroy event");
  check(cudaStreamDestroy(older), cudaSuccess, "destroy older stream");
  check(cudaStreamDestroy(newer), cudaSuccess, "destroy newer stream");
  check(cudaStreamDestroy(empty), cudaSuccess, "destroy empty stream");
}
