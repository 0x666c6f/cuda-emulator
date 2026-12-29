// SPDX-License-Identifier: Apache-2.0
// Votes and matches by the words of PTX, apart from the emulator: each lane is a host thread, and the last one of a group to call works out the answer.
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
struct Call { int state = 0, op = 0; uint32_t mask = 0, answer = 0; int same = 0; uint64_t bits = 0; };  // state: 0 runs, 1 waits, 2 ended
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
    uint32_t members = 0, yes = 0;
    for (int j = 0; j < 32; ++j) if (a.mask >> j & 1 && lanes[j].state == 1) members |= 1u << j, yes |= uint32_t(lanes[j].bits != 0) << j;
    for (int j = 0; j < 32; ++j) {
      if (!(members >> j & 1)) continue;
      uint32_t like = 0;
      for (int k = 0; k < 32; ++k) if (members >> k & 1 && lanes[k].bits == lanes[j].bits) like |= 1u << k;
      Call& c = lanes[j];
      switch (c.op) {
        case 0: c.answer = yes == members; break;
        case 1: c.answer = yes != 0; break;
        case 2: c.answer = yes == members || !yes; break;
        case 3: c.answer = yes; break;
        case 4: case 5: c.answer = like; break;
        default: c.same = like == members, c.answer = c.same ? members : 0;
      }
    }
    for (int j = 0; j < 32; ++j) if (members >> j & 1) lanes[j].state = 0;
    on = runs = true;
  }
  if (on) changed.notify_all();
  else if (waits && !runs) stop("lanes wait for each other: masks or instructions of a group differ");
}
inline Call call(int op, uint32_t mask, uint64_t bits) {
  std::unique_lock<std::mutex> held(lock);
  Call& me = lanes[threadIdx.x];
  if (!(mask >> threadIdx.x & 1)) stop("the mask leaves out the lane that calls");
  me = {1, op, mask, 0, 0, bits};
  look();
  changed.wait(held, [&] { return me.state == 0; });
  return me;
}
template <class T>
uint64_t bits(T v) {
  uint64_t b = 0;
  memcpy(&b, &v, sizeof v);
  return b;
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
static int __all_sync(uint32_t m, int p) { return int(reference::call(0, m, p != 0).answer); }
static int __any_sync(uint32_t m, int p) { return int(reference::call(1, m, p != 0).answer); }
static int __uni_sync(uint32_t m, int p) { return int(reference::call(2, m, p != 0).answer); }
static uint32_t __ballot_sync(uint32_t m, int p) { return reference::call(3, m, p != 0).answer; }
template <class T> static uint32_t __match_any_sync(uint32_t m, T v) { return reference::call(sizeof v == 4 ? 4 : 5, m, reference::bits(v)).answer; }
template <class T> static uint32_t __match_all_sync(uint32_t m, T v, int* same) {
  const reference::Call c = reference::call(sizeof v == 4 ? 6 : 7, m, reference::bits(v));
  *same = c.same;
  return c.answer;
}
