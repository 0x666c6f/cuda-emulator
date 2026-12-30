// SPDX-License-Identifier: Apache-2.0
// Kernels over CUDA's cuda_pipeline.h and cuda_awbarrier.h. nvcc compiles this file for a GPU with the toolkit's headers, and the
// host compiler for the emulator with those of emu/include. Nothing here tells the two apart.
#pragma once
#include <stdint.h>

using nvcuda::experimental::awbarrier;
using nvcuda::experimental::pipeline;
using nvcuda::experimental::segment;

/* The shared memory of the launch. */
extern __shared__ __align__(16) uint8_t smem[];

/* ---- a barrier, step by step ---- */

enum Op : uint32_t { END, INIT, ARRIVE, DROP, TEST, EVEN, ODD, TRY, TRY_EVEN, TRY_ODD, INVAL, COPY };
constexpr uint32_t kSteps = 24, kPrograms = 4096;
struct Step { uint64_t token; /* without the bits below 43: a GB10 leaves there what a register had before */ uint32_t pending, answer; };

/* Thread 0 runs the program of its block: each step is an Op and, above bit 8, a count. */
__global__ void states(const uint32_t* programs, const uint64_t* source, Step* out) {
  __mbarrier_t* const b = (__mbarrier_t*)smem;
  uint64_t* const landing = (uint64_t*)(smem + 16);
  if (threadIdx.x == 0) {
    const uint32_t* const program = programs + blockIdx.x * kSteps;
    uint64_t token = 0;
    for (uint32_t i = 0; i < kSteps; ++i) {
      const uint32_t op = program[i] & 255u, n = program[i] >> 8;
      Step s{};
      if (op == END) break;
      if (op == INIT) __mbarrier_init(b, n);
      if (op == ARRIVE) for (uint32_t k = 0; k < n; ++k) token = __mbarrier_arrive(b);
      if (op == DROP) for (uint32_t k = 0; k < n; ++k) token = __mbarrier_arrive_and_drop(b);
      if (op == TEST) s.answer = __mbarrier_test_wait(b, token);
      if (op == EVEN) s.answer = __mbarrier_test_wait_parity(b, false);
      if (op == ODD) s.answer = __mbarrier_test_wait_parity(b, true);
      if (op == TRY) s.answer = __mbarrier_try_wait(b, token, 100);
      if (op == TRY_EVEN) s.answer = __mbarrier_try_wait_parity(b, false, 100);
      if (op == TRY_ODD) s.answer = __mbarrier_try_wait_parity(b, true, 100);
      if (op == INVAL) __mbarrier_inval(b);
      if (op == COPY) { // one arrival is left: the phase ends when it and the copy are both there
        __pipeline_memcpy_async(landing, source + 2 * (i % 8), 16);
        __pipeline_arrive_on(b);
        token = __mbarrier_arrive(b);
        while (!__mbarrier_test_wait(b, token)) {}
        s.answer = (uint32_t)(landing[0] ^ landing[1]);
      }
      if (op == ARRIVE || op == DROP) s.token = token >> 43, s.pending = __mbarrier_token_pending_count(token);
      out[blockIdx.x * kSteps + i] = s;
    }
  }
}

/* ---- each size of a copy, and each number of bytes filled with zero ---- */

constexpr uint32_t kCopies = 5 + 9 + 17;
__global__ void copies(const uint8_t* source, uint64_t* out) {
  uint64_t* const landing = (uint64_t*)smem;
  for (uint32_t i = threadIdx.x; i < 2 * kCopies; i += blockDim.x) landing[i] = 0x1111111111111111ull * (i % 15 + 1);
  __syncthreads();
  const uint32_t c = threadIdx.x, size = c < 5 ? 4 : c < 14 ? 8 : 16, fill = c < 5 ? c : c < 14 ? c - 5 : c - 14;
  if (c < kCopies) {
    __pipeline_memcpy_async(landing + 2 * c, source + 16 * (c + kCopies * blockIdx.x) + (size < 16 ? size : 0), size, fill);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    out[2 * (c + kCopies * blockIdx.x)] = landing[2 * c];
    out[2 * (c + kCopies * blockIdx.x) + 1] = landing[2 * c + 1];
  }
}

/* The same copies by the names of sm_80_rt.h. */
__global__ void copies80(const uint8_t* source, uint64_t* out) {
  uint64_t* const landing = (uint64_t*)smem;
  for (uint32_t i = threadIdx.x; i < 2 * kCopies; i += blockDim.x) landing[i] = 0x1111111111111111ull * (i % 15 + 1);
  __syncthreads();
  const uint32_t c = threadIdx.x;
  if (c >= kCopies) return;
  const void* const from = __nv_associate_access_property(source + 16 * (c + kCopies * blockIdx.x), 0);
  if (c < 5) __nv_memcpy_async_shared_global_4(landing + 2 * c, from, c);
  else if (c < 14) __nv_memcpy_async_shared_global_8(landing + 2 * c, from, c - 5);
  else __nv_memcpy_async_shared_global_16(landing + 2 * c, from, c - 14);
  __pipeline_commit();
  __pipeline_wait_prior(0);
  out[2 * (c + kCopies * blockIdx.x)] = landing[2 * c];
  out[2 * (c + kCopies * blockIdx.x) + 1] = landing[2 * c + 1];
}

/* ---- the class pipeline: objects of many sizes, segments, and batches waited for in turn ---- */

template <uint32_t BYTES, uint32_t ALIGN>
struct alignas(ALIGN) Object { uint8_t b[BYTES]; };
constexpr uint32_t kObjects = 12, kObjectBytes = 64;
template <class T>
__device__ void object(uint8_t* landing, const uint8_t* source, uint8_t* out, pipeline& pipe) {
  nvcuda::experimental::memcpy_async(*(T*)landing, *(const T*)source, pipe);
  const size_t batch = pipe.commit();
  // The header's wait(batch) lets the newest groups go on, as many as were committed from this batch on, so also this one. wait(batch + 1) waits for it.
  pipe.wait(batch + 1);
  for (uint32_t i = 0; i < kObjectBytes; ++i) out[i] = landing[i];
}
template <class T, size_t TO, size_t FROM>
__device__ void part(uint8_t* landing, const uint8_t* source, uint8_t* out, pipeline& pipe) {
  nvcuda::experimental::memcpy_async(segment<TO>((T*)landing), segment<FROM>((const T*)source), pipe);
  pipe.commit_and_wait();
  for (uint32_t i = 0; i < kObjectBytes; ++i) out[i] = landing[i];
}
__global__ void objects(const uint8_t* source, uint8_t* out) {
  uint64_t* const memory = (uint64_t*)smem;
  for (uint32_t i = threadIdx.x; i < kObjects * kObjectBytes / 8; i += blockDim.x) memory[i] = 0xEEEEEEEEEEEEEEEEull;
  __syncthreads();
  const uint32_t t = threadIdx.x;
  if (t >= kObjects) return;
  uint8_t* const landing = (uint8_t*)memory + t * kObjectBytes;
  source += t * kObjectBytes, out += t * kObjectBytes;
  pipeline pipe;
  if (t == 0) object<Object<4, 4>>(landing, source, out, pipe);
  if (t == 1) object<Object<8, 8>>(landing, source, out, pipe);
  if (t == 2) object<Object<16, 16>>(landing, source, out, pipe);
  if (t == 3) object<Object<12, 4>>(landing, source, out, pipe);
  if (t == 4) object<Object<48, 16>>(landing, source, out, pipe);
  if (t == 5) object<Object<24, 8>>(landing, source, out, pipe);
  if (t == 6) object<Object<6, 2>>(landing, source, out, pipe);
  if (t == 7) object<Object<7, 1>>(landing, source, out, pipe);
  if (t == 8) part<int, 4, 4>(landing, source, out, pipe);
  if (t == 9) part<int, 4, 3>(landing, source, out, pipe);
  if (t == 10) part<short, 4, 1>(landing, source, out, pipe);
  if (t == 11) part<uint8_t, 16, 5>(landing, source, out, pipe);
}

/* Four batches in flight. Each round starts one and takes the oldest. */
constexpr uint32_t kRounds = 24, kStages = 4;
__global__ void batches(const uint32_t* source, uint32_t* out) {
  uint32_t* const mine = (uint32_t*)smem + threadIdx.x * kStages * 4;
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  pipeline pipe;
  uint32_t sum = t;
  for (uint32_t r = 0; r < kRounds + kStages - 1; ++r) {
    if (r < kRounds) nvcuda::experimental::memcpy_async(segment<4>(mine + 4 * (r % kStages)), segment<4>(source + 4 * ((t * 7 + r * 13) % 4096)), pipe);
    pipe.commit();
    if (r < kStages - 1) continue;
    pipe.wait_prior<kStages - 1>();
    const uint32_t* const got = mine + 4 * ((r - (kStages - 1)) % kStages);
    for (uint32_t k = 0; k < 4; ++k) sum = sum * 0x9E3779B1u + got[k];
  }
  out[t] = sum;
}

/* ---- the class awbarrier ---- */

/* One warp fills a buffer by copies while the others wait for them by the barrier, and all swap two buffers each round. The last
 * thread leaves half way. */
constexpr uint32_t kBuffer = 128;
template <int WAY>
__device__ void wait_for(awbarrier& b, awbarrier::arrival_token token, bool phase) {
  if (WAY == 0) b.wait(token);
  if (WAY == 1) while (!b.try_wait(token, 1000)) {}
  if (WAY == 2) while (!b.try_wait_parity(phase, 1000)) {}
  if (WAY == 3) while (!b.timed_wait(token, 50)) {}
  if (WAY == 4) while (!b.timed_wait_parity(phase, 5000)) {}
}
template <int WAY>
__global__ void exchange(const uint32_t* source, uint32_t* out) {
  uint32_t(*const buffer)[kBuffer] = (uint32_t(*)[kBuffer])smem;
  awbarrier* const barrier = (awbarrier*)(smem + 8 * kBuffer);
  const uint32_t t = threadIdx.x, n = blockDim.x;
  if (t == 0) {
    init(barrier, n);
    init(barrier + 1, n);
  }
  __syncthreads();
  pipeline pipe;
  uint32_t sum = t;
  for (uint32_t r = 0; r < kRounds; ++r) {
    awbarrier& b = barrier[r % 2];
    if (t < 32) {
      for (uint32_t i = t; i < kBuffer / 4; i += 32)
        nvcuda::experimental::memcpy_async(segment<4>(buffer[r % 2] + 4 * i), segment<4>(source + 4 * ((blockIdx.x * 5 + r * kBuffer / 4 + i) % 4096)), pipe);
      pipe.arrive_on(b);
    }
    wait_for<WAY>(b, b.arrive(), r / 2 % 2);  // each round has three phases of its barrier, so the parity changes from one to the next
    for (uint32_t i = 0; i < kBuffer; ++i) sum = sum * 0x9E3779B1u + buffer[r % 2][i];
    // The buffer is written again in two rounds. By then all have read it.
    b.arrive_and_wait();
    const bool leaves = t == n - 1 && r >= kRounds / 2;
    if (leaves) b.arrive_and_drop();
    else b.arrive_and_wait();
    if (leaves && r == kRounds / 2 + 1) break;
  }
  out[blockIdx.x * n + t] = sum;
}

/* ---- in which memory an address is ---- */

__global__ void spaces(const uint32_t* global, uint32_t* out) {
  uint32_t* const shared = (uint32_t*)smem;
  uint32_t local[4];
  local[threadIdx.x % 4] = threadIdx.x;
  *(volatile uint32_t*)&shared[threadIdx.x] = local[threadIdx.x % 4];
  const void* const p[] = {global, global + 1000, (const uint8_t*)global + 3, shared, shared + 3, local, local + 3, nullptr};
  for (uint32_t i = 0; i < 8; ++i)
    out[32 * i + threadIdx.x] = __isGlobal(p[i]) | __isShared(p[i]) << 8 | __isLocal(p[i]) << 16 | __isConstant(p[i]) << 24;
  out[8 * 32 + threadIdx.x] = (uint32_t)(__cvta_generic_to_global(global + threadIdx.x) - (size_t)global);
  const long long start = clock64();
  __nanosleep(1000);
  out[9 * 32 + threadIdx.x] = clock64() - start > 0;
  const clock_t start32 = clock();
  __nanosleep(1000);
  out[10 * 32 + threadIdx.x] = (int)clock() - (int)start32 > 0;
}

/* ---- what the host gives them, and what it prints ---- */

inline uint32_t mixed(uint64_t x) {
  x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ x >> 27) * 0x94D049BB133111EBull;
  return (uint32_t)(x ^ x >> 31);
}
/* Programs that keep the rules of PTX: no arrival when none is expected, and only tokens of this phase or the one before it,
 * and a wait that has seen each phase end before the next arrival. */
inline void write_programs(uint32_t* out) {
  const uint32_t counts[] = {1, 2, 3, 5, 31, 32, 33, 64, 1000, 16383, 65536, 1048575};
  for (uint32_t p = 0; p < kPrograms; ++p) {
    uint64_t rng = 0x9E3779B97F4A7C15ull * (p + 1);
    const auto draw = [&](uint32_t n) { return mixed(rng += 0x9E3779B97F4A7C15ull) % n; };
    uint32_t expected = 0, pending = 0, phase = 0, of_token = 0;
    bool token = false, valid = false, ended = false;
    for (uint32_t i = 0; i < kSteps; ++i) {
      uint32_t op, n = 0;
      if (!valid) {
        op = INIT, n = expected = pending = counts[draw(p % 4 ? 8 : 12)], phase = 0, token = false, valid = true, ended = false;
      } else {
        op = ARRIVE + draw(10);
        if ((op == ARRIVE || op == DROP) && !pending) op = EVEN;
        if (op == COPY && (pending != 1 || expected == 0)) op = pending && pending < 40000 ? ARRIVE : ODD;
        if (!ended && (op == TEST || op == TRY) && (!token || phase - of_token > 1)) op = ODD;
        if (op == INVAL && draw(3)) op = EVEN;
        if (ended) op = (draw(2) ? TEST : TRY) + (token ? 0 : 1 + (phase - 1) % 2), ended = false;
        if (op == ARRIVE || op == DROP) {
          n = draw(3) && pending < 40000 ? pending : 1 + draw(pending < 40 ? pending : 40);
          if (op == DROP && n == expected && draw(4)) n = 1;
          pending -= n, expected -= op == DROP ? n : 0, token = true, of_token = phase;
        }
        if (op == COPY) pending = 0, token = true, of_token = phase;
        if (!pending && expected && (op == ARRIVE || op == DROP || op == COPY)) ++phase, pending = expected, ended = op != COPY;
        if (op == INVAL) valid = false;
      }
      out[p * kSteps + i] = op | n << 8;
    }
  }
}
