// SPDX-License-Identifier: Apache-2.0
// The kernels of the cluster tests and their launches. nvcc compiles this file for a GB10 (capture.cu) and g++ for the emulator (replay.cpp). No kernel differs.
// Only the barrier object and copy_to_all() have a body for each: their instructions are inline PTX.
#pragma once
#include <stdint.h>

#include <vector>

extern __shared__ uint32_t smem[];

#define RANK __clusterRelativeBlockRank()
#define SIZE __clusterSizeInBlocks()
#define T threadIdx.x
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()

__device__ inline uint32_t block_number() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }
__device__ inline uint32_t mixed(uint32_t v) {
  v = (v ^ (v >> 16)) * 0x45D9F3Bu;
  v = (v ^ (v >> 16)) * 0x45D9F3Bu;
  return v ^ (v >> 16);
}
template <class V>
__device__ inline V* at_rank(V* p, uint32_t rank) { return static_cast<V*>(__cluster_map_shared_rank(p, rank)); }

// ---- where a block is, and what the pointer functions say ----
constexpr uint32_t kPlaceWords = 64;
__global__ void k_place(uint32_t* out) {
  if (T) return;
  uint32_t* o = out + kPlaceWords * block_number();
  uint32_t n = 0, local = 0;
  const dim3 dims[4] = {__clusterDim(), __clusterRelativeBlockIdx(), __clusterGridDimInClusters(), __clusterIdx()};
  for (int i = 0; i < 4; i++) o[n++] = dims[i].x, o[n++] = dims[i].y, o[n++] = dims[i].z;
  o[n++] = __clusterDimIsSpecified();
  o[n++] = RANK;
  o[n++] = SIZE;
  const void* p[3] = {smem + 3, out, &local};
  for (int i = 0; i < 3; i++) o[n++] = __isCtaShared(p[i]), o[n++] = __isClusterShared(p[i]);
  o[n++] = __cluster_query_shared_rank(p[0]);
  for (uint32_t bit = 0; bit < 3; bit++) {
    const uint2 m = __cluster_map_shared_multicast(smem + 5 * bit, bit == 2 ? 0xFFFFFFFFu : 0xA5u << bit);
    o[n++] = m.x, o[n++] = m.y;
  }
  // Another block's address: whose it is, and the way back from it.
  const uint32_t to = (RANK + 1) % SIZE;
  uint32_t* q = at_rank(smem + 3, to);
  o[n++] = __isCtaShared(q);
  o[n++] = __isClusterShared(q);
  o[n++] = __cluster_query_shared_rank(q);
  o[n++] = at_rank(q, RANK) == smem + 3;
  o[n++] = __cluster_query_shared_rank(at_rank(q, SIZE - 1));
  o[n++] = __cluster_map_shared_multicast(q, 1u).x;
  o[n++] = local;
}

// ---- every block gives a part to every other one: loads and stores of 1 to 16 bytes in another block's shared memory ----
// Shared memory: a word for each thread, then one 16-byte place for each thread that others write.
__global__ void k_exchange(uint32_t* out, const uint32_t* in, uint32_t rounds, uint32_t wrong) {
  const uint32_t threads = blockDim.x, me = block_number() * threads + T;
  uint4* mail = reinterpret_cast<uint4*>(smem + ((threads + 3u) & ~3u));
  uint32_t v = in[me];
  for (uint32_t round = 0; round < rounds; round++) {
    const uint32_t step = 1 + round + wrong;
    smem[T] = v;
    META;
    const uint32_t from = (RANK + step) % SIZE, to = (RANK + SIZE - step % SIZE) % SIZE, t = (T + 7 * round + 1) % threads;
    const uint32_t word = at_rank(smem, from)[t];
    uint4 give;
    give.x = word, give.y = v ^ round, give.z = me, give.w = mixed(word + me);
    // The same 16 bytes each time, in another width.
    uint4* there = at_rank(mail, to) + T;
    const uint32_t part[4] = {give.x, give.y, give.z, give.w};
    if (round % 5 == 0) *there = give;
    if (round % 5 == 1) for (int i = 0; i < 4; i++) reinterpret_cast<uint32_t*>(there)[i] = part[i];
    if (round % 5 == 2) for (int i = 0; i < 8; i++) reinterpret_cast<uint16_t*>(there)[i] = uint16_t(part[i / 2] >> (16 * (i % 2)));
    if (round % 5 == 3) for (int i = 0; i < 16; i++) reinterpret_cast<uint8_t*>(there)[i] = uint8_t(part[i / 4] >> (8 * (i % 4)));
    if (round % 5 == 4) for (int i = 0; i < 2; i++) reinterpret_cast<unsigned long long*>(there)[i] = part[2 * i] | (unsigned long long)part[2 * i + 1] << 32;
    META;
    const uint4 got = mail[T];
    v = mixed(got.x + 3 * got.y + 5 * got.z + 7 * got.w);
    out[round * gridDim.x * gridDim.y * gridDim.z * threads + me] = round % 2 ? v : got.x;
    META;
  }
}

// ---- FP32 through distributed shared memory: the bits of every kind of number, and a sum in the order of the ranks ----
__global__ void k_floats(float* out, const float* in) {
  const uint32_t threads = blockDim.x, block = block_number(), me = block * threads + T;
  float* mine = reinterpret_cast<float*>(smem);
  mine[T] = in[me];
  META;
  const uint32_t all = gridDim.x * gridDim.y * gridDim.z * threads;
  out[me] = at_rank(mine, SIZE - 1 - RANK)[threads - 1 - T];
  float sum = 0.0f;
  for (uint32_t r = 0; r < SIZE; r++) sum = __fadd_rn(sum, at_rank(mine, r)[T]);
  out[all + me] = sum;
  META;  // no block ends while another one reads
}

// ---- threads that end: the barrier does not wait for them ----
__global__ void k_leave(uint32_t* out, uint32_t how) {
  const uint32_t me = block_number() * blockDim.x + T;
  smem[T] = me;
  out[me] = 1;
  if (how == 0 && T >= 32) return;       // whole warps
  if (how == 1 && T % 32 >= 5) return;   // some lanes of each
  if (how == 2 && RANK == 1) return;     // a block
  __cluster_barrier_arrive();
  if (how == 3 && RANK == 1) return;     // behind the arrival, without a wait
  if (how == 4 && T % 32 == 9) return;
  __cluster_barrier_wait();
  out[me] = 2;
  if (how == 5 && (T + RANK) % 3 == 0) return;
  for (int i = 0; i < 3; i++) META;
  out[me] = 3 + how;
}

// ---- `__shared__` variables of the kernel itself in another block ----
__global__ void k_variables(uint32_t* out) {
  __shared__ uint32_t first[40];
  __shared__ uint16_t second[70];
  const uint32_t block = block_number();
  if (T < 40) first[T] = 1000 * block + T;
  second[T % 70] = uint16_t(77 * block + T % 70);
  smem[T] = block;
  META;
  uint32_t v = 0;
  for (uint32_t r = 0; r < SIZE; r++) v = mixed(v + at_rank(first, r)[(T + r) % 40] + 3 * at_rank(second, r)[(5 * T + r) % 32] + at_rank(smem, r)[T]);
  out[block * blockDim.x + T] = v + 65536 * __isCtaShared(first) + 131072 * __cluster_query_shared_rank(at_rank(second, SIZE - 1));
  META;
}

// ---- atomics in another block, and a word handed on without a barrier ----
// A chain: rank r waits for the count in its own memory, reads the word that rank r - 1 wrote, and writes the next one.
__global__ void k_chain(uint32_t* out, uint32_t laps) {
  const uint32_t block = block_number();
  if (T < 4) smem[T] = 0;
  META;
  atomicAdd(at_rank(smem + 2, T % SIZE), T + 1);
  META;
  if (T == 0) {
    const uint32_t n = SIZE, next = (RANK + 1) % n;
    for (uint32_t lap = 0; lap < laps; lap++) {
      uint32_t word = block / n + 1;
      if (RANK || lap) {
        while (*(volatile uint32_t*)smem < lap + (RANK ? 1u : 0u)) __threadfence_cluster();
        __threadfence_cluster();
        word = smem[1];
      }
      out[block * (laps + 1) + lap] = word;
      *at_rank(smem + 1, next) = mixed(word + RANK);
      __threadfence_cluster();
      atomicAdd(at_rank(smem, next), 1u);
    }
    out[block * (laps + 1) + laps] = smem[2];
  }
  META;
}

// ---- arrive, work, wait: with the relaxed arrival, a fence orders the memory ----
__global__ void k_split(uint32_t* out) {
  const uint32_t me = block_number() * blockDim.x + T;
  smem[T] = mixed(me);
  __threadfence_cluster();
  __cluster_barrier_arrive_relaxed();
  uint32_t v = me;
  for (int i = 0; i < 20; i++) v = mixed(v);  // of the lane alone
  __cluster_barrier_wait();
  __threadfence_cluster();
  out[me] = v ^ at_rank(smem, RANK ^ (SIZE > (RANK ^ 1u) ? 1u : 0u))[T];
  META;
}

// ---- one copy that several blocks get ----
// Shared memory: a barrier object of 8 bytes, and from byte 16 on 32 bytes for each block that sends.
#if defined(__CUDACC__) && !defined(CUDA_EMU_NVCC)
__device__ inline uint32_t in_shared(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ inline void ready_for(uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(in_shared(smem)) : "memory");
  asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }" ::"r"(in_shared(smem)), "r"(bytes) : "memory");
}
__device__ inline void copy_to_all(uint32_t* to, const uint32_t* from, uint32_t mask) {
  const uint2 a = __cluster_map_shared_multicast(to, mask), b = __cluster_map_shared_multicast(smem, mask);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], 32, [%2], %3;" ::"r"(a.x), "l"(from), "r"(b.x), "h"(uint16_t(a.y)) : "memory");
}
__device__ inline void await_all() {
  uint32_t done = 0;
  while (!done)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(in_shared(smem)) : "memory");
}
#else
inline void ready_for(uint32_t bytes) { smem[0] = bytes; }
inline void copy_to_all(uint32_t* to, const uint32_t* from, uint32_t mask) {
  const uint2 a = __cluster_map_shared_multicast(to, mask), b = __cluster_map_shared_multicast(smem, mask);
  for (uint32_t r = 0; r < SIZE; r++)
    if (void* const p = emu::cluster_multicast_target(a, r)) {
      memcpy(p, from, 32);
      __threadfence_cluster();
      atomicAdd(static_cast<uint32_t*>(emu::cluster_multicast_target(b, r)), uint32_t(-32));
    }
}
inline void await_all() {
  while (*(volatile uint32_t*)smem) __threadfence_cluster();
  __threadfence_cluster();
}
#endif
__global__ void k_multicast(uint32_t* out, const uint32_t* in) {
  const uint32_t n = SIZE, block = block_number(), full = (1u << n) - 1u;
  uint32_t* const place = smem + 4;
  // Block r sends to all but the one behind it. So each block gets the words of all but one.
  if (T == 0) {
    for (uint32_t i = 0; i < 8 * n; i++) place[i] = 0xEEEE0000u + i;
    ready_for(32 * (n - 1));
  }
  META;
  if (T == 5) copy_to_all(place + 8 * RANK, in + 8 * block, full & ~(1u << (RANK + 1) % n));
  __syncwarp();  // the emulator lets another lane of the warp run only here
  if (T == 0) {
    await_all();
    for (uint32_t i = 0; i < 8 * n; i++) out[8 * n * block + i] = place[i];
  }
  META;
}

// ---- the launches ----
struct Result {
  std::string name;
  std::vector<uint32_t> words;
};
struct Shape3 { uint32_t x, y, z; };

inline uint32_t number(uint64_t& s) {
  s ^= s << 13, s ^= s >> 7, s ^= s << 17;
  return uint32_t(s >> 32);
}

// Test: buffer(n) gives n words that the kernel can use, zero at the start. launch(kernel, grid, block, bytes, cluster, arguments...) runs a kernel.
template <class Test>
std::vector<Result> all_cases(Test& test) {
  std::vector<Result> results;
  const auto keep = [&](const std::string& name, const uint32_t* p, size_t n) { results.push_back({name, std::vector<uint32_t>(p, p + n)}); };
  const auto text = [](Shape3 s) { return std::to_string(s.x) + "x" + std::to_string(s.y) + "x" + std::to_string(s.z); };
  struct Launch { Shape3 grid, cluster; };
  const Launch places[] = {{{5, 1, 1}, {0, 0, 0}}, {{3, 2, 2}, {0, 0, 0}}, {{4, 1, 1}, {1, 1, 1}}, {{6, 1, 1}, {2, 1, 1}},  {{4, 6, 2}, {2, 3, 1}}, {{4, 4, 2}, {2, 2, 2}},
                           {{3, 2, 2}, {1, 2, 2}}, {{3, 1, 8}, {1, 1, 4}}, {{16, 1, 1}, {8, 1, 1}}, {{9, 1, 1}, {9, 1, 1}}, {{6, 4, 1}, {3, 4, 1}}, {{10, 3, 2}, {5, 1, 2}}};
  for (const Launch& l : places) {
    const size_t blocks = size_t(l.grid.x) * l.grid.y * l.grid.z;
    uint32_t* out = test.buffer(blocks * kPlaceWords);
    test.launch(k_place, l.grid, 64, 256, l.cluster, out);
    keep("place " + text(l.grid) + " by " + text(l.cluster), out, blocks * kPlaceWords);
  }
  const auto exchange = [&](Shape3 grid, Shape3 cluster, uint32_t threads, uint32_t rounds, uint32_t wrong) {
    const size_t n = size_t(grid.x) * grid.y * grid.z * threads;
    uint32_t *out = test.buffer(n * rounds), *in = test.buffer(n);
    uint64_t seed = 0x9E3779B97F4A7C15ull + n;
    for (size_t i = 0; i < n; i++) in[i] = number(seed);
    test.launch(k_exchange, grid, threads, 20 * threads, cluster, out, (const uint32_t*)in, rounds, wrong);
    keep("exchange " + text(grid) + " by " + text(cluster) + ", " + std::to_string(threads) + " threads" + (wrong ? ", the wrong block" : ""), out, n * rounds);
  };
  for (uint32_t size = 1; size <= 8; size++) exchange({2 * size, 1, 1}, {size, 1, 1}, 64, 10, 0);
  exchange({4, 6, 1}, {2, 3, 1}, 32, 10, 0);
  exchange({4, 2, 4}, {2, 2, 2}, 96, 10, 0);
  exchange({12, 1, 1}, {12, 1, 1}, 64, 12, 0);
  exchange({2, 1, 1}, {2, 1, 1}, 1024, 5, 0);
  exchange({6, 1, 1}, {3, 1, 1}, 64, 10, 1);
  {
    const uint32_t kinds[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC12345u, 0x7F800001u, 0xFFBFFFFFu, 0x3F800000u, 0xB3800000u};
    for (uint32_t size : {2u, 5u, 8u})
      for (int numbers : {0, 1}) {
        const size_t n = size_t(size) * 2 * 128;
        uint32_t *out = test.buffer(2 * n), *in = test.buffer(n);
        uint64_t seed = 77 + size;
        // First every kind, and then numbers alone whose sums do not overflow.
        for (size_t i = 0; i < n; i++) in[i] = numbers ? (number(seed) & 0x80FFFFFFu) | (number(seed) % 40u) << 24 : i % 3 ? number(seed) : kinds[i / 3 % 14];
        test.launch(k_floats, {2 * size, 1, 1}, 128, 512, {size, 1, 1}, (float*)out, (const float*)in);
        keep("floats, " + std::to_string(size) + " blocks, " + (numbers ? "finite" : "all kinds"), out, 2 * n);
      }
  }
  for (uint32_t how = 0; how < 7; how++)
    for (uint32_t size : {2u, 4u}) {
      uint32_t* out = test.buffer(2 * size * 96);
      test.launch(k_leave, {2 * size, 1, 1}, 96, 384, {size, 1, 1}, out, how);
      keep("leave " + std::to_string(how) + ", " + std::to_string(size) + " blocks", out, 2 * size * 96);
    }
  for (uint32_t size : {1u, 3u, 8u}) {
    uint32_t* out = test.buffer(2 * size * 64);
    test.launch(k_variables, {2 * size, 1, 1}, 64, 256, {size, 1, 1}, out);
    keep("variables, " + std::to_string(size) + " blocks", out, 2 * size * 64);
  }
  for (uint32_t size : {2u, 3u, 8u}) {
    const uint32_t laps = 9;
    uint32_t* out = test.buffer(3 * size * (laps + 1));
    test.launch(k_chain, {3 * size, 1, 1}, 64, 64, {size, 1, 1}, out, laps);
    keep("chain, " + std::to_string(size) + " blocks", out, 3 * size * (laps + 1));
  }
  for (uint32_t size : {1u, 3u, 8u}) {
    uint32_t* out = test.buffer(2 * size * 256);
    test.launch(k_split, {2 * size, 1, 1}, 256, 1024, {size, 1, 1}, out);
    keep("split, " + std::to_string(size) + " blocks", out, 2 * size * 256);
  }
  for (uint32_t size : {2u, 3u, 5u, 8u}) {
    const size_t n = 16 * size * size;
    uint32_t *out = test.buffer(n), *in = test.buffer(16 * size);
    uint64_t seed = 5 + size;
    for (uint32_t i = 0; i < 16 * size; i++) in[i] = number(seed);
    test.launch(k_multicast, {2 * size, 1, 1}, 32, 16 + 32 * size, {size, 1, 1}, out, (const uint32_t*)in);
    keep("multicast, " + std::to_string(size) + " blocks", out, n);
  }
  return results;
}

// The results as a file: for each its name, its number of words and the words.
inline bool write(const char* path, const std::vector<Result>& results) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  bool ok = true;
  for (const Result& r : results) {
    const uint32_t n[2] = {uint32_t(r.name.size()), uint32_t(r.words.size())};
    ok &= fwrite(n, 4, 2, f) == 2 && fwrite(r.name.data(), 1, n[0], f) == n[0] && fwrite(r.words.data(), 4, n[1], f) == n[1];
  }
  return !fclose(f) && ok;
}
