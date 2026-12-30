// SPDX-License-Identifier: Apache-2.0
// Reductions by the words of PTX for redux.sync, apart from the emulator: each lane is a host thread, and the last one of a group to call works out the answer.
// It waits for the lanes of the mask that have not ended.
// What PTX leaves undefined stops.
#pragma once
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <condition_variable>
#include <mutex>

#define __global__ static
#define __device__
struct Index { uint32_t x; };
static thread_local Index threadIdx, blockIdx;

namespace reference {
struct Call { int state = 0, op = 0; uint32_t mask = 0, value = 0; };  // state: 0 runs, 1 waits, 2 ended
inline Call lanes[32];
inline std::mutex lock;
inline std::condition_variable changed;
[[noreturn]] inline void stop(const char* why) {
  fprintf(stderr, "reference: %s\n", why);
  abort();
}
inline void look() {
  bool on = false, runs = false, waits = false;
  for (int i = 0; i < 32; ++i) {
    Call& a = lanes[i];
    runs |= a.state == 0;
    if (a.state != 1) continue;
    bool there = true;
    for (int j = 0; j < 32; ++j) {
      if (!(a.mask >> j & 1) || lanes[j].state == 2) continue;
      there &= lanes[j].state == 1 && lanes[j].mask == a.mask && lanes[j].op == a.op;  // one that waits for others can still come
    }
    if (!there) { waits = true; continue; }
    uint32_t members = 0;
    for (int j = 0; j < 32; ++j) if (a.mask >> j & 1 && lanes[j].state == 1) members |= 1u << j;
    int64_t r = 0;
    bool first = true;
    for (int j = 31; j >= 0; --j) {
      if (!(members >> j & 1)) continue;
      const bool is_signed = a.op == 4 || a.op == 6 || a.op == 8;
      const int64_t v = is_signed ? int64_t(int32_t(lanes[j].value)) : int64_t(lanes[j].value);
      if (first) r = v;
      else if (a.op == 0) r &= v;
      else if (a.op == 1) r |= v;
      else if (a.op == 2) r ^= v;
      else if (a.op < 5) r += v;
      else if (a.op < 7) r = v < r ? v : r;
      else r = v > r ? v : r;
      first = false;
    }
    for (int j = 0; j < 32; ++j) if (members >> j & 1) lanes[j].value = uint32_t(r);
    for (int j = 0; j < 32; ++j) if (members >> j & 1) lanes[j].state = 0;
    on = runs = true;
  }
  if (on) changed.notify_all();
  else if (waits && !runs) stop("lanes wait for each other: masks or instructions of a group differ");
}
inline uint32_t call(int op, uint32_t mask, uint32_t v) {
  std::unique_lock<std::mutex> held(lock);
  Call& me = lanes[threadIdx.x];
  if (!(mask >> threadIdx.x & 1)) stop("the mask leaves out the lane that calls");
  me = {1, op, mask, v};
  look();
  changed.wait(held, [&] { return me.state == 0; });
  return me.value;
}
template <class Kernel>
void launch(uint32_t blocks, const Kernel& kernel) {
  struct Start { uint32_t lane, blocks; const Kernel* k; pthread_barrier_t* between; } starts[32];
  pthread_barrier_t between;
  pthread_barrier_init(&between, nullptr, 32);
  pthread_t hosts[32];
  for (uint32_t t = 0; t < 32; ++t) {
    starts[t] = {t, blocks, &kernel, &between};
    pthread_create(&hosts[t], nullptr, [](void* p) -> void* {
      const Start& s = *(Start*)p;
      threadIdx.x = s.lane;
      for (blockIdx.x = 0; blockIdx.x < s.blocks; ++blockIdx.x) {
        lanes[s.lane].state = 0;
        pthread_barrier_wait(s.between);
        (*s.k)();
        {
          std::lock_guard<std::mutex> held(lock);
          lanes[s.lane].state = 2;
          look();
        }
        pthread_barrier_wait(s.between);
      }
      return nullptr;
    }, &starts[t]);
  }
  for (pthread_t h : hosts) pthread_join(h, nullptr);
}
}  // namespace reference
static uint32_t __reduce_and_sync(uint32_t m, uint32_t v) { return reference::call(0, m, v); }
static uint32_t __reduce_or_sync(uint32_t m, uint32_t v) { return reference::call(1, m, v); }
static uint32_t __reduce_xor_sync(uint32_t m, uint32_t v) { return reference::call(2, m, v); }
static uint32_t __reduce_add_sync(uint32_t m, uint32_t v) { return reference::call(3, m, v); }
static int __reduce_add_sync(uint32_t m, int v) { return int(reference::call(4, m, uint32_t(v))); }
static uint32_t __reduce_min_sync(uint32_t m, uint32_t v) { return reference::call(5, m, v); }
static int __reduce_min_sync(uint32_t m, int v) { return int(reference::call(6, m, uint32_t(v))); }
static uint32_t __reduce_max_sync(uint32_t m, uint32_t v) { return reference::call(7, m, v); }
static int __reduce_max_sync(uint32_t m, int v) { return int(reference::call(8, m, uint32_t(v))); }
