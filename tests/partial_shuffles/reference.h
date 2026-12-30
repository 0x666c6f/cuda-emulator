// SPDX-License-Identifier: Apache-2.0
// Shuffles by the pseudocode of shfl.sync in PTX, apart from the emulator: each lane is a host thread, and the last one of a group to call moves the values.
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
struct Call { int state = 0, op = 0; uint32_t mask = 0, b = 0, c = 0; uint64_t bits = 0, answer = 0; };  // state: 0 runs, 1 waits, 2 ended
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
    for (uint32_t lane = 0; lane < 32; ++lane) {
      if (!(members >> lane & 1)) continue;
      Call& me = lanes[lane];
      const uint32_t bval = me.b & 31, cval = me.c & 31, mask = me.c >> 8 & 31, highest = (lane & mask) | (cval & ~mask), lowest = lane & mask;
      uint32_t from = 0;
      bool in = false;
      switch (me.op) {
        case 0: from = lowest | (bval & ~mask), in = from <= highest; break;
        case 1: from = lane - bval, in = int(from) >= int(lowest); break;
        case 2: from = lane + bval, in = from <= highest; break;
        default: from = lane ^ bval, in = from <= highest;
      }
      if (!in) from = lane;
      if (!(members >> from & 1)) stop("the lane that a shuffle reads does not take part in it");
      me.answer = lanes[from].bits;
    }
    for (int j = 0; j < 32; ++j) if (members >> j & 1) lanes[j].state = 0;
    on = runs = true;
  }
  if (on) changed.notify_all();
  else if (waits && !runs) stop("lanes wait for each other: masks or instructions of a group differ");
}
/* CUDA's width as the operand c of PTX, as sm_30_intrinsics.hpp has it. */
template <class T>
T call(int op, uint32_t mask, T v, uint32_t operand, int width) {
  if (width < 1 || width > 32 || width & (width - 1)) stop("a width that is no power of two up to 32");
  std::unique_lock<std::mutex> held(lock);
  Call& me = lanes[threadIdx.x];
  if (!(mask >> threadIdx.x & 1)) stop("the mask leaves out the lane that calls");
  me = {1, op, mask, operand, uint32_t(32 - width) << 8 | (op == 1 ? 0u : 31u), 0, 0};
  memcpy(&me.bits, &v, sizeof v);
  look();
  changed.wait(held, [&] { return me.state == 0; });
  memcpy(&v, &me.answer, sizeof v);
  return v;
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
template <class T> static T __shfl_sync(uint32_t m, T v, int o, int w) { return reference::call(0, m, v, uint32_t(o), w); }
template <class T> static T __shfl_up_sync(uint32_t m, T v, uint32_t o, int w) { return reference::call(1, m, v, o, w); }
template <class T> static T __shfl_down_sync(uint32_t m, T v, uint32_t o, int w) { return reference::call(2, m, v, o, w); }
template <class T> static T __shfl_xor_sync(uint32_t m, T v, int o, int w) { return reference::call(3, m, v, uint32_t(o), w); }
