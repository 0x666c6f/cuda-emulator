// SPDX-License-Identifier: Apache-2.0
// cuda::atomic, cuda::atomic_ref, and libcu++'s pipeline, latch and semaphore, which are made of them. The same source for nvcc on a GB10 and for the emulator. README.md has the commands
#include <cuda/atomic>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/latch>
#include <cuda/launch>
#include <cuda/pipeline>
#include <cuda/semaphore>

#include "lines.h"

struct Piped {  // global memory by two stages in shared memory, which half of the block fills and the other half reads
  static constexpr int kPart = 256;
  __device__ void operator()(int* out, const int* in, int parts) const {
    __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, 2> state;
    __shared__ int stage[2][kPart];
    struct Block { __device__ int size() const { return blockDim.x; } __device__ int thread_rank() const { return threadIdx.x; } __device__ void sync() const { __syncthreads(); } } group;
    const bool fills = threadIdx.x < blockDim.x / 2; const int half = blockDim.x / 2, t = threadIdx.x % half;
    auto pipe = cuda::make_pipeline(group, &state, fills ? cuda::pipeline_role::producer : cuda::pipeline_role::consumer);
    for (int part = 0; part < parts; part++) {
      const size_t at = size_t(blockIdx.x * parts + part) * kPart; int* const mine = stage[part % 2];
      if (fills) { pipe.producer_acquire(); for (int i = t; i < kPart; i += half) cuda::memcpy_async(mine + i, in + at + i, 4, pipe); pipe.producer_commit(); }
      else { pipe.consumer_wait(); for (int i = t; i < kPart; i += half) out[at + i] = mine[i] * 2 + mine[kPart - 1 - i]; pipe.consumer_release(); }
    }
  }
};
struct Waiting {  // a latch for the block, and a semaphore that lets two of its threads in at once
  __device__ void operator()(int* out, int* most) const {
    alignas(cuda::latch<cuda::thread_scope_block>) __shared__ char latch_at[sizeof(cuda::latch<cuda::thread_scope_block>)];
    alignas(8) __shared__ char semaphore_at[sizeof(cuda::counting_semaphore<cuda::thread_scope_block, 2>)];
    __shared__ int given[64], inside, high;
    auto* const latch = reinterpret_cast<cuda::latch<cuda::thread_scope_block>*>(latch_at); auto* const semaphore = reinterpret_cast<cuda::counting_semaphore<cuda::thread_scope_block, 2>*>(semaphore_at);
    const int t = threadIdx.x;
    if (!t) { new (latch) cuda::latch<cuda::thread_scope_block>(blockDim.x); new (semaphore) cuda::counting_semaphore<cuda::thread_scope_block, 2>(2); inside = high = 0; }
    __syncthreads();
    given[t] = t * t + blockIdx.x; latch->arrive_and_wait();
    const int sum = given[(t + 1) % 64] + given[(t + 40) % 64];
    semaphore->acquire(); atomicMax(&high, atomicAdd(&inside, 1) + 1); atomicSub(&inside, 1); semaphore->release();
    __syncthreads();
    out[blockIdx.x * 64 + t] = sum; if (!t) atomicMax(most, high);
  }
};
struct Four { int a, b, c, d; __host__ __device__ friend bool operator==(const Four& x, const Four& y) { return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d; } };
template <class T> __device__ T number(int i) {  // for each type its ends, zeros, NaNs and others
  static const unsigned long long bits[8] = {0, 0x8000000080000000ull, 0x7FFFFFFF7FFFFFFFull, 0xFFFFFFFFFFFFFFFFull, 0x0000000100000001ull, 0x3FF000003F800001ull, 0x7FF000017F800001ull, 0xC12E848000400080ull};
  if constexpr (sizeof(T) == 16) return {i, i * 3, -i, i % 3}; else { T v; memcpy(&v, &bits[i % 8], sizeof v); return v; }
}
/* Every function of an atomic, each thread on a word of its own: what it gave back, and what the word was at the end. The orders and scopes go around */
template <class T, cuda::thread_scope Scope, bool Ref> struct Each {
  template <class A, class F> __device__ static void put(T*& out, A& a, F f) { *out++ = f(a); *out++ = a.load(cuda::memory_order_relaxed); }
  __device__ void operator()(T* words, T* out) const {
    const int t = threadIdx.x; T* const word = reinterpret_cast<T*>(reinterpret_cast<char*>(words) + 16 * t); const T x = number<T>(t), y = number<T>(t / 8), z = number<T>(t / 64); *word = x; out += t * 48;
    using A = cuda::std::conditional_t<Ref, cuda::atomic_ref<T, Scope>, cuda::atomic<T, Scope>&>;
    A a = [&]() -> A { if constexpr (Ref) return A(*word); else return *new (word) cuda::atomic<T, Scope>(x); }();
    const cuda::memory_order orders[] = {cuda::memory_order_relaxed, cuda::memory_order_acquire, cuda::memory_order_release, cuda::memory_order_acq_rel, cuda::memory_order_seq_cst}; const auto order = orders[t % 5];
    T* end = out + 48;
    put(out, a, [=](auto& w) { return w.exchange(y, order); });
    put(out, a, [=](auto& w) { w.store(x, t % 2 ? cuda::memory_order_release : cuda::memory_order_seq_cst); return w.load(t % 2 ? cuda::memory_order_acquire : cuda::memory_order_seq_cst); });
    put(out, a, [=](auto& w) { T want = t % 3 ? x : y; const bool yes = w.compare_exchange_strong(want, z, order); return yes ? z : want; });
    put(out, a, [=](auto& w) { T want = z; while (!w.compare_exchange_weak(want, y, cuda::memory_order_acq_rel, cuda::memory_order_relaxed)) if (t % 2) break; return want; });
    if constexpr (cuda::std::is_arithmetic_v<T>) {
      put(out, a, [=](auto& w) { w.store(x); return w.fetch_add(y, order); }); const T less = y == y ? y : T(1);  // -NaN of FP64 keeps its sign on a GB10, whatever the atomic
      put(out, a, [=](auto& w) { w.store(x); return w.fetch_sub(less, order); });
      put(out, a, [=](auto& w) { w.store(x); return w.fetch_max(y, order); }); put(out, a, [=](auto& w) { w.store(x); return w.fetch_min(y, order); });
    }
    if constexpr (cuda::std::is_integral_v<T>) {
      put(out, a, [=](auto& w) { w.store(x); return w.fetch_and(y, order); }); put(out, a, [=](auto& w) { w.store(x); return w.fetch_or(y, order); }); put(out, a, [=](auto& w) { w.store(x); return w.fetch_xor(y, order); });
      put(out, a, [=](auto& w) { return T(w++); }); put(out, a, [=](auto& w) { return T(--w); }); put(out, a, [=](auto& w) { return T(w += z); }); put(out, a, [=](auto& w) { return T(w |= z); });
    }
    while (out < end) *out++ = T{};
  }
};
template <class T, cuda::thread_scope Scope, bool Ref> void each(cuda::stream_ref stream, const char* name) {
  Out words(stream, 512 * 4), out(stream, 512 * 48 * sizeof(T) / 4);
  cuda::launch(stream, cuda::make_config(cuda::block_dims<512>(), cuda::grid_dims<1>()), Each<T, Scope, Ref>{}, reinterpret_cast<T*>(words.p), reinterpret_cast<T*>(out.p)); out.print(name);
}
struct Many {  // all threads of all blocks on the same words, and a message by wait and notify
  __device__ void operator()(int* words, int* out) const {
    const int me = blockIdx.x * blockDim.x + threadIdx.x; auto* const w = reinterpret_cast<cuda::atomic<int>*>(words); auto* const wide = reinterpret_cast<cuda::atomic<unsigned long long>*>(words + 8);
    w[0].fetch_add(me); w[1].fetch_max(me * 7 % 1000); w[2].fetch_min(-(me * 11 % 777)); w[3].fetch_xor(me * 2654435761u); w[4].fetch_or(1 << me % 31); w[5].fetch_and(~(1 << me % 13));
    wide->fetch_add(me * 1234567890123ull); cuda::atomic_ref<short>(reinterpret_cast<short*>(words)[13]).fetch_add(me);
    int old = w[7].load(); while (!w[7].compare_exchange_weak(old, old * 3 + 1 > 1000000 ? 5 : old + 2)) {}
    __shared__ cuda::atomic<int, cuda::thread_scope_block> turn; __shared__ int message;
    if (!threadIdx.x) { new (&turn) cuda::atomic<int, cuda::thread_scope_block>(0); message = 0; }
    __syncthreads();
    if (threadIdx.x == 5) { message = blockIdx.x * 3 + 1; turn.store(1, cuda::memory_order_release); turn.notify_all(); }
    if (threadIdx.x >= 32) { turn.wait(0, cuda::memory_order_acquire); out[me] = message; } else out[me] = 0;
  }
};
struct Turns {  // a lock that all warps of a block want, and loops that wait by looking
  __device__ void operator()(int* out) const {
    __shared__ cuda::atomic<int, cuda::thread_scope_block> lock, stage; __shared__ int count, sum;
    const int t = threadIdx.x;
    if (!t) { new (&lock) cuda::atomic<int, cuda::thread_scope_block>(0); new (&stage) cuda::atomic<int, cuda::thread_scope_block>(0); count = sum = 0; }
    __syncthreads();
    if (t % 32 == 3) {  // one of each warp: lanes of one warp that want a lock can stand still on a GB10
      while (lock.exchange(1, cuda::memory_order_acquire)) {}
      count += 1; sum += t * t + blockIdx.x;
      lock.store(0, cuda::memory_order_release);
    }
    __syncthreads();
    const int mine = t / 32;  // the warps one after the other, the last one first
    while (stage.load(cuda::memory_order_acquire) != 32 * (3 - mine)) {}
    out[blockIdx.x * 128 + t] = count + sum; __syncwarp(); if (t % 32 == 7) sum = sum * 3 + mine;
    __syncwarp();
    int none = -1; while (!stage.compare_exchange_weak(none, none + 1, cuda::memory_order_acq_rel)) {}
    __syncthreads();
    if (!t) out[blockIdx.x * 128] = sum;
  }
};

int main() {
  cuda::stream stream{cuda::devices[0]};
  each<int, cuda::thread_scope_device, false>(stream, "int"); each<unsigned, cuda::thread_scope_block, false>(stream, "unsigned, of a block"); each<long long, cuda::thread_scope_system, false>(stream, "long long, of the system");
  each<unsigned long long, cuda::thread_scope_device, true>(stream, "unsigned long long, a reference"); each<signed char, cuda::thread_scope_device, true>(stream, "signed char, a reference"); each<unsigned short, cuda::thread_scope_block, false>(stream, "unsigned short");
  each<float, cuda::thread_scope_device, false>(stream, "float"); each<double, cuda::thread_scope_block, true>(stream, "double, a reference"); each<Four, cuda::thread_scope_device, true>(stream, "16 bytes, a reference"); each<int*, cuda::thread_scope_device, false>(stream, "a pointer");
  { Out words(stream, 16), o(stream, 128 * 40); cudaMemset(words.p, 0, 64); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims<40>()), Many{}, words.p, o.p); words.print("words of all blocks"); o.print("a message by wait and notify"); }
  { Out o(stream, 128 * 6); cuda::launch(stream, cuda::make_config(cuda::block_dims<128>(), cuda::grid_dims<6>()), Turns{}, o.p); o.print("a lock, and warps in turn"); }
  { std::vector<int> host(256 * 5 * 7); for (size_t i = 0; i < host.size(); i++) host[i] = int(i * 2654435761u); Out o(stream, host.size()), in(stream, host.size()); cudaMemcpy(in.p, host.data(), host.size() * 4, cudaMemcpyHostToDevice);
    cuda::launch(stream, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims(7)), Piped{}, o.p, in.p, 5); o.print("a pipeline"); }
  { Out o(stream, 64 * 9), most(stream, 1); cudaMemset(most.p, 0, 4); cuda::launch(stream, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims(9)), Waiting{}, o.p, most.p); o.print("a latch and a semaphore");
    int most_in = 0; cudaMemcpy(&most_in, most.p, 4, cudaMemcpyDeviceToHost); printf("inside at once: %s\n", most_in == 1 || most_in == 2 ? "1 or 2" : "wrong"); }
}
