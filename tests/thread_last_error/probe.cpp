// SPDX-License-Identifier: Apache-2.0
// Both builds run the same schedule on two persistent host threads.
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#ifdef __CUDACC__
#include <cuda_runtime.h>
__global__ void empty() {}
#endif

namespace {
enum Op { peek, get, properties, warp, bad_attribute, basic, extended, syntax };
struct Step {
  Op op;
  int arg = 0;  // device ordinal for queries, block width for launches
};
constexpr const char *names[] = {"peek", "get", "properties", "warp", "bad-attribute",
                                 "basic", "extended", "syntax"};
// Even entries run on A, odd entries on B. In particular B first observes
// its slot after A has failed. Keep pending errors across successful calls.
constexpr Step steps[] = {
    {properties, -1}, {peek},
    {peek},           {basic, 0},
    {warp},           {properties},
    {basic, 32},      {extended, 32},
    {get},            {peek},
    {get},            {get},
    {peek},           {get},

    {extended, 1025}, {warp, -1},
    {properties},     {basic, 1024},
    {syntax, 32},     {syntax, 32},
    {peek},           {get},
    {get},            {get},

    {warp, -1},       {bad_attribute},
    {basic, 0},       {properties, -1},
    {peek},           {peek},
    {get},            {get},

    {syntax, 0},      {warp},
    {extended, 32},   {syntax, 1025},
    {get},            {peek},
    {warp},           {get},
    {bad_attribute},  {extended, 0},
    {get},            {get},
    {basic, 1024},    {extended, 1024},
    {get},            {get},
};
constexpr unsigned size = sizeof(steps) / sizeof(steps[0]);

#ifdef __CUDACC__
int observe() { return cudaPeekAtLastError(); }

int run(Step s, int &value) {
  switch (s.op) {
    case peek: return observe();
    case get: return cudaGetLastError();
    case properties: {
      cudaDeviceProp p{};
      p.major = value;
      const auto status = cudaGetDeviceProperties(&p, s.arg);
      value = p.major;
      return status;
    }
    case warp: return cudaDeviceGetAttribute(&value, cudaDevAttrWarpSize, s.arg);
    case bad_attribute: return cudaDeviceGetAttribute(&value, cudaDevAttrMax, s.arg);
    case basic: return cudaLaunchKernel(reinterpret_cast<const void *>(empty), 1, s.arg,
                                        nullptr, 0, nullptr);
    case extended: {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = 1;
      cfg.blockDim = s.arg;
      return cudaLaunchKernelExC(&cfg, reinterpret_cast<const void *>(empty), nullptr);
    }
    case syntax:
      empty<<<1, s.arg>>>();
      return observe();  // launch syntax has no immediate return value
  }
  std::terminate();
}
#else
// Test-only adapter for the device and empty grid in this sweep. Threads
// execute in a fixed order, so even the deliberately shared slot is race-free.
bool shared;
int &slot() {
  static thread_local int local = 0;
  static int global = 0;
  return shared ? global : local;
}

int observe() { return slot(); }

int record(int status) {
  if (status != 0) slot() = status;
  return status;
}

int run(Step s, int &value) {
  constexpr int invalid_value = 1, invalid_device = 101;
  switch (s.op) {
    case peek: return observe();
    case get: return std::exchange(slot(), 0);
    case properties:
    case warp:
    case bad_attribute:
      if (s.arg != 0) return record(invalid_device);
      if (s.op == bad_attribute) return record(invalid_value);
      value = s.op == properties ? 12 : 32;
      return record(0);
    case basic:
    case extended:
    case syntax: {
      // One block, no dynamic shared memory. The kernel body is empty.
      const int status = record(s.arg < 1 || s.arg > 1024 ? invalid_value : 0);
      return s.op == syntax ? observe() : status;
    }
  }
  std::terminate();
}
#endif

void replay() {
  std::mutex mutex;
  std::condition_variable changed;
  unsigned next = 0;
  auto worker = [&](unsigned id) {
    for (unsigned i = id; i < size; i += 2) {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] { return next == i; });
      const Step s = steps[i];
      int value = -99;
      const int status = run(s, value);
      const int first = observe();
      const int second = observe();
      std::printf("%02u %c %s %d %d %d %d %d\n", i, 'A' + id, names[s.op],
                  s.arg, status, value, first, second);
      ++next;
      lock.unlock();
      changed.notify_one();
    }
  };
  std::thread a(worker, 0), b(worker, 1);
  a.join();
  b.join();
}
}  // namespace

int main(int argc, char **argv) {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  if (argc != 1 || cudaGetDeviceProperties(&p, 0) != cudaSuccess ||
      p.major != 12 || p.minor != 1 || !std::strstr(p.name, "GB10")) return 2;
#else
  shared = argc == 2 && !std::strcmp(argv[1], "--shared");
  if (argc != 1 && !shared) return 2;
#endif
  replay();
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) return 3;
#endif
}
