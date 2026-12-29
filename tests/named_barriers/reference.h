// SPDX-License-Identifier: Apache-2.0
// The named barriers by the words of PTX, apart from the emulator: each thread of a block is a host thread, and one lock guards what they wait for.
// It is here to hold the expected outcomes of check.cpp to something that shares nothing with the scheduler of the emulator.
#pragma once
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#include <condition_variable>
#include <mutex>
#include <vector>

#define __global__ static
#define __device__
#define __shared__
#define __align__(n) __attribute__((aligned(n)))
struct Index { uint32_t x; };
static thread_local Index threadIdx;
static Index blockIdx;
static const Index blockDim = {128};

namespace reference {
constexpr uint32_t kAll = UINT32_MAX;
struct Thread { bool ended = false, waits = false; uint32_t id = 0, count = 0; };
inline std::mutex lock;
inline std::condition_variable changed;
inline std::vector<Thread> threads;
[[noreturn]] inline void stop(const char* why) {
  fprintf(stderr, "reference: %s\n", why);
  abort();
}
/* Lets go whom it can. The lock is held. */
inline void look() {
  std::vector<uint32_t> at[16];
  bool one_runs = false;
  for (uint32_t w = 0; w < threads.size() / 32; ++w) {
    const Thread* first = nullptr;
    bool all_wait = true, alike = true;
    for (uint32_t i = 0; i < 32; ++i) {
      const Thread& t = threads[32 * w + i];
      if (t.ended) continue;
      if (!t.waits) { all_wait = false; continue; }
      if (!first) first = &t;
      alike &= t.id == first->id && t.count == first->count;
    }
    one_runs |= !all_wait;
    if (!first || !all_wait) continue;
    if (!alike) stop("lanes of a warp are at different barriers or give different counts");
    at[first->id].push_back(w);
  }
  uint32_t warps = 0;
  for (uint32_t w = 0; w < threads.size() / 32; ++w) {
    bool here = false;
    for (uint32_t i = 0; i < 32; ++i) here |= !threads[32 * w + i].ended;
    warps += here;
  }
  bool gone_on = false, some = false;
  for (const auto& here : at) {
    if (here.empty()) continue;
    some = true;
    uint32_t count = 0;
    for (uint32_t w : here) {
      uint32_t of = 0;
      for (uint32_t i = 0; i < 32; ++i) if (!threads[32 * w + i].ended) of = threads[32 * w + i].count;
      if (count && of != count) stop("warps give different counts at one barrier");
      count = of;
    }
    const uint32_t need = count == kAll ? warps : count / 32;
    if (here.size() < need) continue;
    for (uint32_t k = 0; k < need; ++k)
      for (uint32_t i = 0; i < 32; ++i) threads[32 * here[k] + i].waits = false;
    gone_on = true;
  }
  if (gone_on) changed.notify_all();
  else if (some && !one_runs) stop("all threads wait and no barrier has as many as it needs");
}
inline void wait(uint32_t id, uint32_t count) {
  std::unique_lock<std::mutex> held(lock);
  if (id > 15) stop("no such barrier");
  if (count != kAll && (!count || count % 32 || count > threads.size())) stop("no such count");
  Thread& me = threads[threadIdx.x];
  me = {false, true, id, count};
  look();
  changed.wait(held, [&] { return !me.waits; });
}
template <class Kernel>
void launch(uint32_t blocks, const Kernel& kernel) {
  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
    threads.assign(128, Thread{});
    std::vector<pthread_t> hosts(128);
    struct Start { uint32_t t; const Kernel* k; };
    std::vector<Start> starts;
    for (uint32_t t = 0; t < 128; ++t) starts.push_back({t, &kernel});
    for (uint32_t t = 0; t < 128; ++t)
      pthread_create(&hosts[t], nullptr, [](void* p) -> void* {
        const Start& s = *(Start*)p;
        threadIdx.x = s.t;
        (*s.k)();
        std::lock_guard<std::mutex> held(lock);
        threads[s.t].ended = true;
        look();
        return nullptr;
      }, &starts[t]);
    for (pthread_t h : hosts) pthread_join(h, nullptr);
  }
}
}  // namespace reference
#define __barrier_sync(id) reference::wait((id), reference::kAll)
#define __barrier_sync_count(id, count) reference::wait((id), (count))
#define __syncthreads() __barrier_sync(0)
