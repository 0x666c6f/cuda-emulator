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
  cudaStream_t first = nullptr, second = nullptr;
  cudaEvent_t event = nullptr, control = nullptr;
  check(cudaSetDevice(0), "select device");
  check(cudaStreamCreateWithFlags(&first, cudaStreamNonBlocking), "create first stream");
  check(cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking), "create second stream");
  check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create measured event");
  check(cudaEventCreateWithFlags(&control, cudaEventDisableTiming), "create independent control event");
  check(cudaEventRecord(event, first), "record event on first stream");
  check(cudaEventRecord(control, first), "record independent control on first stream");
  check(cudaStreamSynchronize(first), "complete both first-stream recordings");
  const auto initial = cudaEventQuery(event);

  Gate gate;
  std::thread submit([&] {
    check(cudaSetDevice(0), "select device on submitter");
    check(cudaLaunchHostFunc(second, wait_for_release, &gate), "submit host function");
  });
  {
    std::unique_lock<std::mutex> lock(gate.mutex);
    if (!gate.changed.wait_for(lock, std::chrono::seconds(10), [&gate] { return gate.entered; })) {
      std::fprintf(stderr, "host function did not enter the gate\n");
      std::exit(2);
    }
  }

  check(cudaEventRecord(event, second), "re-record event behind held work on second stream");
  const auto pending = cudaEventQuery(event);
  const auto control_complete = cudaEventQuery(control);
  bool gate_held;
  {
    std::lock_guard<std::mutex> lock(gate.mutex);
    gate_held = !gate.expired;
    gate.release = true;
  }
  gate.changed.notify_one();
  submit.join();
  check(cudaStreamSynchronize(second), "complete the second-stream recording");
  const auto complete = cudaEventQuery(event);
  check(cudaEventDestroy(control), "destroy independent event");
  check(cudaEventDestroy(event), "destroy measured event");
  check(cudaStreamDestroy(second), "destroy second stream");
  check(cudaStreamDestroy(first), "destroy first stream");

  if (!gate_held) {
    std::fprintf(stderr, "host function timed out before both queries were observed\n");
    return 2;
  }
  std::printf("initial_complete=%d\nrerecorded_pending=%d\nindependent_complete=%d\nrerecorded_complete=%d\n",
              static_cast<int>(initial), static_cast<int>(pending),
              static_cast<int>(control_complete), static_cast<int>(complete));
}
