// SPDX-License-Identifier: Apache-2.0
// Lanes that wait in libcu++ at block scope for one that comes later, the last of the block. One file for nvcc and for the emulator.
// A waiter gives what it read behind the wait, which the publisher wrote before it released: every order of the lanes has the same words.
#include <stdint.h>
#include <new>
#include <cuda/atomic>
#include <cuda/barrier>
#include <cuda/latch>
#include <cuda/semaphore>

#ifndef LOOKED
#define LOOKED(ready)  // the emulator counts here how many had to wait
#endif
#ifdef NO_WAIT
#define HOLD(wait)  // a control: the waiters go on at once
#else
#define HOLD(wait) wait
#endif
#ifdef EARLY  // a control for the race check: the publisher releases, and then it writes
#define PUBLISH(write, release) \
  release;                      \
  write
#else
#define PUBLISH(write, release) \
  write;                        \
  release
#endif
constexpr cuda::thread_scope kBlock = cuda::thread_scope_block;
constexpr int kRounds = 3;
extern __shared__ __align__(16) unsigned char room[];

__device__ __forceinline__ uint32_t mix(uint32_t block, uint32_t round, uint32_t t) { return (block * 1000003u + round * 8191u + t + 1u) * 0x9E3779B1u; }
template <class T>
__device__ __forceinline__ T* at(int offset) { return reinterpret_cast<T*>(room + offset); }
// Behind the 128 bytes of the objects: one word for each thread
__device__ __forceinline__ volatile uint32_t* cells() { return reinterpret_cast<volatile uint32_t*>(room + 128); }
__device__ __forceinline__ uint32_t sum_of_others(uint32_t last) {
  uint32_t sum = 0;
  for (uint32_t i = 0; i < last; ++i) sum += cells()[i];
  return sum;
}

// Each kernel: `publish` 0 is the control without a publisher, whose waiters never go on. It must not run on a device.
__global__ void atomic_wait(uint32_t* out, int publish) {
  using Word = cuda::atomic<int, kBlock>;
  const uint32_t t = threadIdx.x, last = blockDim.x - 1, b = blockIdx.x;
  Word *const go = at<Word>(0), *const back = at<Word>(64);
  if (t == 0) new (go) Word(0), new (back) Word(0);
  __syncthreads();
  for (int r = 0; r < kRounds; ++r) {
    uint32_t got;
    if (t == last) {
      PUBLISH(cells()[last] = mix(b, r, last), if (publish) go->store(r + 1, cuda::memory_order_release));
      go->notify_all();
      for (int n; (n = back->load(cuda::memory_order_acquire)) != int(last) * (r + 1);) back->wait(n, cuda::memory_order_acquire);
      got = sum_of_others(last);
    } else {
      LOOKED(go->load() != r);
      HOLD(go->wait(r, cuda::memory_order_acquire));
      got = cells()[last];
      cells()[t] = mix(b, r, t);
      back->fetch_add(1, cuda::memory_order_release), back->notify_all();
    }
    out[(b * blockDim.x + t) * kRounds + r] = got;
  }
}

__global__ void latch_wait(uint32_t* out, int publish) {
  using Latch = cuda::latch<kBlock>;
  const uint32_t t = threadIdx.x, last = blockDim.x - 1, b = blockIdx.x;
  Latch *const go = at<Latch>(0), *const back = at<Latch>(64);
  for (int r = 0; r < kRounds; ++r) {
    __syncthreads();
    if (t == 0) new (go) Latch(1), new (back) Latch(last);
    __syncthreads();
    uint32_t got;
    if (t == last) {
      PUBLISH(cells()[last] = mix(b, r, last), if (publish) go->count_down());
      back->wait();
      got = sum_of_others(last);
    } else {
      LOOKED(go->try_wait());
      HOLD(go->wait());
      got = cells()[last];
      cells()[t] = mix(b, r, t);
      back->count_down();
    }
    out[(b * blockDim.x + t) * kRounds + r] = got;
  }
}

__global__ void semaphore_wait(uint32_t* out, int publish) {
  using Semaphore = cuda::counting_semaphore<kBlock>;
  const uint32_t t = threadIdx.x, last = blockDim.x - 1, b = blockIdx.x;
  Semaphore *const go = at<Semaphore>(0), *const back = at<Semaphore>(64);
  for (int r = 0; r < kRounds; ++r) {
    __syncthreads();
    if (t == 0) new (go) Semaphore(0), new (back) Semaphore(0);
    __syncthreads();
    uint32_t got;
    if (t == last) {
      PUBLISH(cells()[last] = mix(b, r, last), if (publish) go->release(last));
      for (uint32_t i = 0; i < last; ++i) back->acquire();
      got = sum_of_others(last);
    } else {
      const bool now = go->try_acquire();
      LOOKED(now);
      if (!now) HOLD(go->acquire());
      got = cells()[last];
      cells()[t] = mix(b, r, t);
      back->release();
    }
    out[(b * blockDim.x + t) * kRounds + r] = got;
  }
}

// All lanes arrive, and the last one is what the others wait for. The token of a phase is taken apart from the wait in every second round.
__global__ void barrier_wait(uint32_t* out, int publish) {
  using Barrier = cuda::barrier<kBlock>;
  const uint32_t t = threadIdx.x, n = blockDim.x, last = n - 1, b = blockIdx.x;
  Barrier* const all = at<Barrier>(0);
  if (t == 0) new (all) Barrier(n);
  __syncthreads();
  for (int r = 0; r < kRounds; ++r) {
    if (t == last && !publish) return;
#ifdef EARLY
    if (t == last) {
      auto token = all->arrive();
      cells()[t] = mix(b, r, t);
      all->wait(static_cast<decltype(token)&&>(token));
      all->arrive_and_wait();
      continue;
    }
#endif
    cells()[t] = mix(b, r, t);
    if (r % 2) {
      auto token = all->arrive();
      LOOKED(t == last);
      HOLD(all->wait(static_cast<decltype(token)&&>(token)));
    } else {
      LOOKED(t == last);
      all->arrive_and_wait();
    }
    const uint32_t got = cells()[(t + 1) % n];
    all->arrive_and_wait();  // before anyone writes for the next round
    out[(b * n + t) * kRounds + r] = got;
  }
}
