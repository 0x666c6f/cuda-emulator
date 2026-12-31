#include <cuda_runtime_api.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered = false;
  bool release = false;
  bool expired = false;
};

static void CUDART_CB wait_for_release(void* data) {
  auto& gate = *static_cast<Gate*>(data);
  std::unique_lock<std::mutex> lock(gate.mutex);
  gate.entered = true;
  gate.changed.notify_one();
  gate.expired = !gate.changed.wait_for(lock, std::chrono::seconds(10),
                                      [&gate] { return gate.release; });
}

static void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s returned %d\n", operation, static_cast<int>(status));
    std::exit(2);
  }
}

int main() {
  cudaStream_t blocked = nullptr, independent = nullptr;
  cudaEvent_t event = nullptr;
  void* device = nullptr;
  void* host = nullptr;
  check(cudaSetDevice(0), "select device");
  check(cudaStreamCreateWithFlags(&blocked, cudaStreamNonBlocking), "create blocked stream");
  check(cudaStreamCreateWithFlags(&independent, cudaStreamNonBlocking), "create independent stream");
  check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create event");
  check(cudaMalloc(&device, 1), "allocate device byte");
  check(cudaMallocHost(&host, 1), "allocate pinned host byte");
  auto* byte = static_cast<unsigned char*>(host);
  *byte = 0;
  const auto unrecorded = cudaEventQuery(event);

  Gate gate;
  std::thread submit([&] {
    check(cudaSetDevice(0), "select device on submitter");
    check(cudaLaunchHostFunc(blocked, wait_for_release, &gate), "submit host function");
  });
  {
    std::unique_lock<std::mutex> lock(gate.mutex);
    if (!gate.changed.wait_for(lock, std::chrono::seconds(10), [&gate] { return gate.entered; })) {
      std::fprintf(stderr, "host function did not enter the gate\n");
      std::exit(2);
    }
  }

  check(cudaEventRecord(event, blocked), "record behind gated host function");
  const auto pending = cudaEventQuery(event);
  check(cudaMemsetAsync(device, 0x5a, 1, independent), "enqueue independent write");
  check(cudaMemcpyAsync(host, device, 1, cudaMemcpyDeviceToHost, independent), "enqueue independent read");
  check(cudaStreamSynchronize(independent), "synchronize independent stream");
  const auto still_pending = cudaEventQuery(event);
  const unsigned int independent_byte = *byte;
  bool gate_held;
  {
    std::lock_guard<std::mutex> lock(gate.mutex);
    gate_held = !gate.expired;
    gate.release = true;
  }
  gate.changed.notify_one();
  submit.join();
  check(cudaStreamSynchronize(blocked), "synchronize blocked stream after release");
  const auto complete = cudaEventQuery(event);

  check(cudaEventDestroy(event), "destroy event");
  check(cudaStreamDestroy(independent), "destroy independent stream");
  check(cudaStreamDestroy(blocked), "destroy blocked stream");
  check(cudaFreeHost(host), "free pinned host byte");
  check(cudaFree(device), "free device byte");
  if (!gate_held) {
    std::fprintf(stderr, "host function timed out before independent progress was observed\n");
    return 2;
  }
  std::printf("unrecorded=%d\npending=%d\nindependent_byte=%u\nstill_pending=%d\ncomplete=%d\n",
              static_cast<int>(unrecorded), static_cast<int>(pending), independent_byte,
              static_cast<int>(still_pending), static_cast<int>(complete));
}
