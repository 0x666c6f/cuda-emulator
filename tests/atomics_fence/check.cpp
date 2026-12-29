// SPDX-License-Identifier: Apache-2.0
// atomicXor on 32 and 64 bits, atomicAdd on 64 bits, and the memory fences. Synthetic, on the CPU.
#define CUDA_EMU_ATOMIC_XOR_U32
#define CUDA_EMU_ATOMIC_XOR_U64
#define CUDA_EMU_ATOMIC_ADD_U64
#define CUDA_EMU_THREADFENCE
#include "cuda_builtins.h"

#include <cstring>
#include <vector>

#include "cases.h"

namespace {
using u64 = unsigned long long;
alignas(128) thread_local uint8_t region[8192];

void expect(bool ok, const char* what) {
  if (ok) return;
  fprintf(stderr, "%s\n", what);
  _exit(1);
}

// ---- literal words: value before, operand, value behind ----
template <class T>
struct Step { T before, operand, after; };
const Step<uint32_t> kXor32[] = {{0x80000007u, 1u, 0x80000006u}, {0x80000006u, 1u, 0x80000007u}, {0x80000007u, 0x80000000u, 7u},
                                 {7u, 0xFFFFFFFFu, 0xFFFFFFF8u}, {0xFFFFFFF8u, 0u, 0xFFFFFFF8u}, {0xFFFFFFF8u, 0xFFFFFFF8u, 0u}};
const Step<u64> kXor64[] = {{0x8000000000000007ull, 1ull, 0x8000000000000006ull},
                            {0x8000000000000006ull, 0x8000000000000000ull, 6ull},
                            {6ull, 0x100000000ull, 0x100000006ull},
                            {0x100000006ull, 0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFEFFFFFFF9ull},
                            {0xFFFFFFFEFFFFFFF9ull, 0ull, 0xFFFFFFFEFFFFFFF9ull}};
const Step<u64> kAdd64[] = {{0xFFFFFFFFull, 1ull, 0x100000000ull},  // the carry goes into the upper half
                            {0x100000000ull, 0xFFFFFFFFFFFFFFFFull, 0xFFFFFFFFull},
                            {0xFFFFFFFFull, 0xFFFFFFFF00000000ull, 0xFFFFFFFFFFFFFFFFull},
                            {0xFFFFFFFFFFFFFFFFull, 1ull, 0ull},
                            {0ull, 0ull, 0ull}};
template <class T, size_t N, class F>
void steps(const Step<T> (&list)[N], F op) {
  struct { T low, word, high; } g = {T(17), list[0].before, T(23)};
  emu::run_grid(1, 32, 64, [&] {
    if (threadIdx.x != 7) return;
    T* const s = (T*)region;
    s[0] = T(31), s[1] = list[0].before, s[2] = T(37);
    for (const auto& x : list) {
      expect(op(&g.word, x.operand) == x.before && g.word == x.after, "a word of global memory");
      expect(op(s + 1, x.operand) == x.before && s[1] == x.after, "a word of shared memory");
    }
    expect(s[0] == T(31) && s[2] == T(37), "a neighbour in shared memory");
  });
  expect(g.low == T(17) && g.high == T(23), "a neighbour in global memory");
}

// ---- every lane of two blocks on one word: each old value is the word that the lane before it left ----
template <class T, class F, class R>
void lanes(uint64_t seed, F op, R plain) {
  emu::B.rng = seed;
  T word = T(0x0123456789ABCDEFull);
  std::vector<std::pair<T, T>> log;  // operand and old value, in the order of the calls
  emu::run_grid(2, 64, 0, [&] {
    const T operand = T(0x9E3779B97F4A7C15ull) * T(1u + threadIdx.x + 64u * blockIdx.x);
    const T old = op(&word, operand);  // a fiber does not yield from here to the next line
    log.push_back({operand, old});
  });
  expect(log.size() == 128, "the number of calls");
  T now = T(0x0123456789ABCDEFull);
  for (const auto& e : log) {
    expect(e.second == now, "an old value");
    now = plain(now, e.first);
  }
  expect(word == now, "the last value");
}

// ---- a checksum of a buffer in the shape of a streaming reader: XOR of the even words, 64-bit sum of the odd ones ----
void checksum(uint64_t seed, uint32_t blocks) {
  emu::B.rng = seed;
  std::vector<uint4> in(1537);
  uint32_t x = 1;
  const auto next = [&] { return x = x * 1664525u + 1013904223u; };
  u64 want[2] = {0, 0}, got[2] = {0, 0};
  for (auto& v : in) {
    v.x = next(), v.y = next() | 0x80000000u, v.z = next(), v.w = next() | 0x80000000u;  // sums over 2^32
    want[0] ^= v.x ^ v.z;
    want[1] += u64(v.y) + v.w;
  }
  emu::run_grid(blocks, 256, 0, [&] {
    __shared__ u64 acc_x, acc_s;
    const size_t per = (in.size() + gridDim.x - 1) / gridDim.x, lo = per * blockIdx.x, hi = lo + per < in.size() ? lo + per : in.size();
    uint32_t even = 0;
    u64 odd = 0;
    for (size_t i = lo + threadIdx.x; i < hi; i += 256) even ^= in[i].x ^ in[i].z, odd += u64(in[i].y) + in[i].w;
    if (!threadIdx.x) acc_x = 0, acc_s = 0;
    __syncthreads();
    atomicXor(&acc_x, u64(even));
    atomicAdd(&acc_s, odd);
    __syncthreads();
    if (!threadIdx.x) {
      __threadfence();
      atomicXor(got, acc_x);
      atomicAdd(got + 1, acc_s);
    }
  });
  expect(want[1] >> 32, "the sum does not reach the upper half");
  expect(got[0] == want[0] && got[1] == want[1], "the checksum");
}

// ---- CRC32C. Each thread takes one 32-bit word and shifts its remainder over the bytes behind it. The XOR is the CRC. ----
uint32_t shifted(uint32_t r, size_t bits) {
  while (bits--) r = (r >> 1) ^ (r & 1u ? 0x82F63B78u : 0u);
  return r;
}
void crc(uint64_t seed, const std::vector<uint8_t>& bytes, uint32_t want) {
  emu::B.rng = seed;
  const size_t n = bytes.size() / 4;
  uint32_t out = 0;
  emu::run_grid(uint32_t(n + 63) / 64, 64, 0, [&] {
    __shared__ uint32_t acc;
    if (!threadIdx.x) acc = 0;
    __syncthreads();
    const size_t i = blockIdx.x * 64 + threadIdx.x;
    if (i < n) {
      uint32_t w;
      memcpy(&w, &bytes[i * 4], 4);
      if (!i) w = ~w;  // the CRC starts with all ones
      atomicXor(&acc, shifted(w, (n - i) * 32));
    }
    __syncthreads();
    if (!threadIdx.x) atomicXor(&out, acc);
  });
  expect(~out == want, "the CRC");
}
uint32_t serial(const std::vector<uint8_t>& bytes) {
  uint32_t r = ~0u;
  for (uint8_t b : bytes) r = shifted(r ^ b, 8);
  return ~r;
}

// ---- refusals ----
void (*inside)() = nullptr;
void callback(emu::Lane* const[32]) { inside(); }
u64 weight[2] = {5, 6};
template <class T, T (*Op)(T*, T)>
void refusals(const std::string& name, const std::string& type) {
  const auto in_lane = [](void (*f)()) {
    emu::run_grid(1, 32, 8, [f] { if (threadIdx.x == 7) f(); });
  };
  const std::string lane = name + " outside a running fiber", aligned = name + " needs an aligned word",
                    shared = name + " outside launch shared memory", read = name + " to read-only weights";
  one(type + " by the host", lane.c_str(), [] { Op((T*)region, 1); });
  one(type + " in a callback", lane.c_str(), [] {
    inside = [] { Op((T*)region, 1); };
    emu::run_grid(1, 32, 8, [] { emu::warp_op(callback, nullptr, 0); });
  });
  one(type + " of null", aligned.c_str(), [&] { in_lane([] { Op(nullptr, 1); }); });
  for (static size_t off = 1; off < sizeof(T); off++)
    one(type + " at offset " + std::to_string(off), aligned.c_str(), [&] { in_lane([] { Op((T*)(region + off), 1); }); });
  one(type + " behind the shared memory", shared.c_str(), [&] { in_lane([] { Op((T*)(region + 8), 0); }); });
  one(type + " on the last word of the shared memory", nullptr, [&] { in_lane([] { Op((T*)(region + 8 - sizeof(T)), 0); }); });
  one(type + " on weights", read.c_str(), [&] { emu::weights(weight, 8); in_lane([] { Op((T*)weight, 0); }); });
  one(type + " inside the weights", read.c_str(), [&] { emu::weights(weight, 16); in_lane([] { Op((T*)(weight + 1), 0); }); });
  one(type + " whose last byte is a weight", read.c_str(), [&] {
    emu::weights((char*)weight + sizeof(T) - 1, 1);
    in_lane([] { Op((T*)weight, 0); });
  });
  one(type + " behind the weights", nullptr, [&] { emu::weights(weight, 8); in_lane([] { Op((T*)(weight + 1), 0); }); });
}
template <void (*Fence)()>
void fences(const std::string& name) {
  one(name + " by the host", "a fence outside a running fiber", [] { Fence(); });
  one(name + " in a callback", "a fence outside a running fiber", [] {
    inside = [] { Fence(); };
    emu::run_grid(1, 32, 8, [] { emu::warp_op(callback, nullptr, 0); });
  });
  // Lane 5 alone calls it, and nobody waits: the lane goes on with its own stores before any other lane runs.
  one(name + " is no barrier", nullptr, [] {
    static int turn = 0;
    emu::run_grid(2, 64, 8, [] {
      const int mine = ++turn;
      if (threadIdx.x % 7 == 5) Fence();
      expect(turn == mine, "another lane ran");
    });
    expect(turn == 128, "the number of lanes");
  });
}
// A value of another type has no function.
template <class P, class V, class = void>
struct Xors { static constexpr bool value = false; };
template <class P, class V>
struct Xors<P, V, decltype(void(atomicXor(std::declval<P*>(), std::declval<V>())))> { static constexpr bool value = true; };
template <class P, class V, class = void>
struct Adds { static constexpr bool value = false; };
template <class P, class V>
struct Adds<P, V, decltype(void(atomicAdd(std::declval<P*>(), std::declval<V>())))> { static constexpr bool value = true; };
static_assert(Xors<uint32_t, uint32_t>::value && Xors<u64, u64>::value && Adds<u64, u64>::value, "the three calls");
static_assert(!Xors<uint32_t, int>::value && !Xors<uint32_t, u64>::value && !Xors<u64, uint32_t>::value && !Xors<u64, long long>::value, "XOR of another type");
static_assert(!Adds<u64, uint32_t>::value && !Adds<u64, long long>::value && !Adds<u64, double>::value, "add of another type");
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  one("XOR of 32 bits, literal words", nullptr, [] { steps(kXor32, [](uint32_t* p, uint32_t v) { return atomicXor(p, v); }); });
  one("XOR of 64 bits, literal words", nullptr, [] { steps(kXor64, [](u64* p, u64 v) { return atomicXor(p, v); }); });
  one("add of 64 bits, literal words", nullptr, [] { steps(kAdd64, [](u64* p, u64 v) { return atomicAdd(p, v); }); });
  std::vector<uint8_t> zeros(32, 0), ones(32, 0xFF), up(32), down(32), longer(4 * 777);
  for (size_t i = 0; i < 32; i++) up[i] = uint8_t(i), down[i] = uint8_t(31 - i);
  for (size_t i = 0; i < longer.size(); i++) longer[i] = uint8_t(i * 167 + i / 251);
  for (uint64_t seed : {1ull, 2ull, 3ull}) {
    const std::string s = ", seed " + std::to_string(seed);
    one("XOR of 32 bits by 128 lanes" + s, nullptr, [&] {
      lanes<uint32_t>(seed, [](uint32_t* p, uint32_t v) { return atomicXor(p, v); }, [](uint32_t a, uint32_t b) { return a ^ b; }); });
    one("XOR of 64 bits by 128 lanes" + s, nullptr, [&] {
      lanes<u64>(seed, [](u64* p, u64 v) { return atomicXor(p, v); }, [](u64 a, u64 b) { return a ^ b; }); });
    one("add of 64 bits by 128 lanes" + s, nullptr, [&] {
      lanes<u64>(seed, [](u64* p, u64 v) { return atomicAdd(p, v); }, [](u64 a, u64 b) { return a + b; }); });
    for (uint32_t blocks : {1u, 3u}) one("a checksum in " + std::to_string(blocks) + " blocks" + s, nullptr, [&] { checksum(seed, blocks); });
    // The first four are in RFC 3720, B.4.
    one("CRC32C of 32 zeros" + s, nullptr, [&] { crc(seed, zeros, 0x8A9136AAu); });
    one("CRC32C of 32 ones" + s, nullptr, [&] { crc(seed, ones, 0x62A8AB43u); });
    one("CRC32C of 32 rising bytes" + s, nullptr, [&] { crc(seed, up, 0x46DD794Eu); });
    one("CRC32C of 32 falling bytes" + s, nullptr, [&] { crc(seed, down, 0x113FDB5Cu); });
    one("CRC32C of 3108 bytes" + s, nullptr, [&] { crc(seed, longer, serial(longer)); });
  }
  refusals<uint32_t, atomicXor>("atomicXor", "XOR of 32 bits");
  refusals<u64, atomicXor>("atomicXor", "XOR of 64 bits");
  refusals<u64, atomicAdd>("atomicAdd", "add of 64 bits");
  fences<__threadfence_block>("__threadfence_block");
  fences<__threadfence>("__threadfence");
  fences<__threadfence_system>("__threadfence_system");
  return told();
}
