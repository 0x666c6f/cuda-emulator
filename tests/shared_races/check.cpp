// SPDX-License-Identifier: Apache-2.0
// The race check on small kernels, each in a process of its own. Linked with cuda_emulator::races it must stop in every
// race and in nothing else. Linked with cuda_emulator::cuda_emulator all kernels run to the end.
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#define CUDA_EMU_ATOMIC_ADD_U32
#define CUDA_EMU_ATOMIC_MAX_U32
#define CUDA_EMU_ENABLE_SYNCTHREADS_OR
#include "api.h"
#include "cuda_builtins.h"
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif

namespace {
constexpr uint32_t kThreads = 64, kSmem = 2048;
alignas(128) uint8_t region[kSmem + 4096];
uint32_t* const s = (uint32_t*)region;
__shared__ uint32_t s_auto[kThreads];
__shared__ uint32_t s_reg[kThreads];
uint32_t global[kThreads];
volatile uint32_t sink, twelve = 12;

struct Three { uint32_t v[3]; };
struct Many { uint32_t v[16]; };
Many many;
void swap_lanes() { sink = __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1); }
void multiply() {
  float c[4] = {};
  const uint32_t a[4] = {}, b[2] = {};
  emu::mma_fp16(c, a, b);
}
uint32_t row(uint32_t lane) {
  uint32_t r[4];
  emu::ldmatrix_x4(r, s + 4 * lane);
  return r[0];
}
void issue(uint32_t to) {
  alignas(16) static const uint32_t from[4] = {7, 7, 7, 7};
  emu::copy_async(s + 4 * to, from, 16);
  emu::copies_commit();
}
void copy(uint32_t to) {
  issue(to);
  emu::copies_wait<0>();
}

#define T threadIdx.x
#define KERNEL(...) [] { __VA_ARGS__; }
struct Case {
  const char *name, *stops;  // the two accesses in the message, or null
  void (*kernel)();
};
// The first access of a pair in the message is the one that ran later: "a/b" allows both orders.
const Case kCases[] = {
    // Another lane's store, and nothing or no more than a warp instruction before the load.
    {"publish", "read/write", KERNEL(s[T] = T; sink = s[T ^ 1])},
    {"publish, shuffle", "read write", KERNEL(s[T] = T; swap_lanes(); sink = s[T ^ 1])},
    {"publish, ballot", "read write", KERNEL(s[T] = T; __ballot_sync(0xFFFFFFFFu, true); sink = s[T ^ 1])},
    {"publish, mma", "read write", KERNEL(s[T] = T; multiply(); sink = s[T ^ 1])},
    {"publish, ldmatrix", "read write", KERNEL(s[T + 512 - 64] = T; row(T); sink = s[(T ^ 1) + 512 - 64])},
    {"publish, syncwarp", nullptr, KERNEL(s[T] = T; __syncwarp(); if (s[T ^ 1] != (T ^ 1)) emu::stop("value"))},
    {"publish, syncthreads", nullptr, KERNEL(s[T] = T; __syncthreads(); if (s[T ^ 33] != (T ^ 33)) emu::stop("value"))},
    {"publish, syncthreads_or", nullptr, KERNEL(s[T] = T; __syncthreads_or(0); if (s[T ^ 33] != (T ^ 33)) emu::stop("value"))},
    {"another warp, syncwarp", "read/write", KERNEL(s[T] = T; __syncwarp(); __syncwarp(); sink = s[T ^ 32])},
    // A store over what another lane may still read.
    {"reuse, shuffle", "write read", KERNEL(s[T] = T; __syncwarp(); sink = s[T ^ 1]; swap_lanes(); s[T] = 1)},
    {"reuse, syncwarp", nullptr, KERNEL(s[T] = T; __syncwarp(); sink = s[T ^ 1]; __syncwarp(); s[T] = 1)},
    {"reuse, another warp read", "write/read",
     KERNEL(if (T < 2 || T == 40) sink = s[0]; __syncwarp(); __syncwarp(); if (T == 1) s[0] = 1)},
    {"reuse, another lane read first", "write read",
     KERNEL(if (T == 1) sink = s[0]; swap_lanes(); if (T == 0) sink = s[0]; swap_lanes(); if (T == 0) sink = s[0], s[0] = 1)},
    {"same value twice", "write write", KERNEL(s[0] = 5)},
    {"one writer, then the block", nullptr, KERNEL(if (T == 9) s[0] = 5; __syncthreads(); if (s[0] != 5) emu::stop("value"))},
    // Bytes, not words, and all sizes.
    {"four bytes of a word", nullptr, KERNEL(region[T] = uint8_t(T))},
    {"a byte of a word", "read/write", KERNEL(if (T < 2) { if (T) sink = region[3]; else s[0] = 5; })},
    {"halfwords", "read/write", KERNEL(uint16_t* h = (uint16_t*)s; if (T < 2) { if (T) sink = h[1]; else region[3] = 5; })},
    {"16 bytes", "read/write", KERNEL(uint4* q = (uint4*)s; if (T < 2) { if (T) global[1] = s[3]; else *q = {1, 2, 3, 4}; })},
    {"12 bytes", "read/write", KERNEL(Three* q = (Three*)s; if (T < 2) { if (T) global[1] = s[2]; else q[0] = q[9]; })},
    {"memcpy", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[2]; else memcpy(s, global, twelve); })},
    {"memmove", "read/write", KERNEL(if (T < 2) { if (T) s[2] = 1; else memmove(global, s, twelve); })},
    {"memset", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[2]; else memset(s, 0, twelve); })},
    {"beside 12 bytes", nullptr, KERNEL(if (T < 2) { if (T) global[1] = s[3]; else memset(s, 0, twelve); })},
    // Of a fixed size, which the compiler can write without a call.
    {"memcpy to, 16", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[3]; else memcpy(s, &many, 16); })},
    {"memcpy from, 16", "read/write", KERNEL(if (T < 2) { if (T) s[3] = 1; else memcpy(&many, s, 16); })},
    {"memcpy to, 64", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else memcpy(s, &many, 64); })},
    {"memmove, 12", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[2]; else memmove(s, &many, 12); })},
    {"memset, 16", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[3]; else memset(s, 0xA5, 16); })},
    {"memset, 64", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else memset(s, 0, 64); })},
    {"beside memset, 16", nullptr, KERNEL(if (T < 2) { if (T) global[1] = s[4]; else memset(s, 0, 16); })},
    {"loop of zeros", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else for (uint32_t i = 0; i < 16; i++) s[i] = 0; })},
    {"loop of copies", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else for (uint32_t i = 0; i < 16; i++) s[i] = many.v[i]; })},
    {"64 bytes assigned", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else *(Many*)s = many; })},
    {"64 bytes cleared", "read/write", KERNEL(if (T < 2) { if (T) global[1] = s[15]; else *(Many*)s = Many{}; })},
    // The tensor core's loads and cp.async.
    {"row of another lane", "ldmatrix write", KERNEL(s[4 * (T ^ 1) + 3] = T; sink = row(T))},
    {"own row", nullptr, KERNEL(s[4 * T] = T; sink = row(T))},
    {"a row read, then stored", "write ldmatrix", KERNEL(row(T); s[4 * (T ^ 1)] = 1)},
    {"cp.async, waited", "read write", KERNEL(copy(T); swap_lanes(); sink = s[4 * (T ^ 1)])},
    {"cp.async, syncwarp", nullptr, KERNEL(copy(T); __syncwarp(); if (s[4 * (T ^ 1)] != 7) emu::stop("value"))},
    {"cp.async, issued over a read", "write read",
     KERNEL(sink = s[4 * (T ^ 1) + 3]; swap_lanes(); issue(T); __syncthreads(); emu::copies_wait<0>())},
    {"cp.async, waited over a read", "read write",
     KERNEL(issue(T); __syncthreads(); sink = s[4 * (T ^ 1) + 3]; swap_lanes(); emu::copies_wait<0>())},
    {"cp.async, read between barriers", "read write",
     KERNEL(issue(T); __syncthreads(); sink = s[4 * (T ^ 1) + 3]; __syncthreads(); emu::copies_wait<0>())},
    {"cp.async, wait1 keeps newer group", "read write",
     KERNEL(issue(T); issue(T + kThreads); __syncthreads(); emu::copies_wait<1>(); __syncthreads();
            sink = s[4 * ((T ^ 1) + kThreads)]; __syncthreads(); emu::copies_wait<0>())},
    {"cp.async, all ordered", nullptr,
     KERNEL(sink = s[4 * (T ^ 1)]; __syncwarp(); issue(T); __syncthreads(); emu::copies_wait<0>(); __syncwarp();
            if (s[4 * (T ^ 1)] != 7) emu::stop("value"))},
    {"cp.async 4B, read between barriers", "read write",
     KERNEL(alignas(4) static const uint32_t from4 = 11; emu::copy_async(s + T, &from4, 4); emu::copies_commit();
            __syncthreads(); sink = s[T ^ 1]; __syncthreads(); emu::copies_wait<0>())},
    {"cp.async 4B, ordered", nullptr,
     KERNEL(alignas(4) static const uint32_t from4 = 11; emu::copy_async(s + T, &from4, 4); emu::copies_commit();
            emu::copies_wait<0>(); __syncthreads(); if (s[T ^ 33] != 11) emu::stop("value"))},
    {"cp.async 8B, read between barriers", "read write",
     KERNEL(alignas(8) static const uint32_t from8[2] = {13, 17}; emu::copy_async(s + 2 * T, from8, 8);
            emu::copies_commit(); __syncthreads(); sink = s[2 * (T ^ 1) + 1]; __syncthreads(); emu::copies_wait<0>())},
    {"cp.async 8B, ordered", nullptr,
     KERNEL(alignas(8) static const uint32_t from8[2] = {13, 17}; emu::copy_async(s + 2 * T, from8, 8);
            emu::copies_commit(); emu::copies_wait<0>(); __syncthreads(); if (s[2 * (T ^ 33) + 1] != 17) emu::stop("value"))},
    // Static __shared__ arrays (unregistered PT_TLS and registered shared_static).
    {"static shared, race", "read/write", KERNEL(s_auto[T] = T; sink = s_auto[T ^ 1])},
    {"static shared, shuffle", "read write", KERNEL(s_auto[T] = T; swap_lanes(); sink = s_auto[T ^ 1])},
    {"static shared, syncwarp", nullptr, KERNEL(s_auto[T] = T; __syncwarp(); if (s_auto[T ^ 1] != (T ^ 1)) emu::stop("value"))},
    {"static shared, syncthreads", nullptr, KERNEL(s_auto[T] = T; __syncthreads(); if (s_auto[T ^ 33] != (T ^ 33)) emu::stop("value"))},
    {"static shared registered, race", "read/write", KERNEL(s_reg[T] = T; sink = s_reg[T ^ 1])},
    {"static shared registered, syncthreads", nullptr, KERNEL(s_reg[T] = T; __syncthreads(); if (s_reg[T ^ 33] != (T ^ 33)) emu::stop("value"))},
    {"static shared func-local, race", "read/write", KERNEL(static __shared__ uint32_t s_loc[kThreads]; s_loc[T] = T; sink = s_loc[T ^ 1])},
    {"static shared func-local, syncwarp", nullptr,
     KERNEL(static __shared__ uint32_t s_loc[kThreads]; s_loc[T] = T; __syncwarp(); if (s_loc[T ^ 1] != (T ^ 1)) emu::stop("value"))},
    {"static shared memmove, race", "read/write",
     KERNEL(if (T < 2) { if (T) s_auto[2] = 1; else memmove(global, s_auto, twelve); })},
    {"static shared memmove, ordered", nullptr,
     KERNEL(if (T < 4) s_auto[T] = 50 + T; __syncthreads(); if (T == 0) memmove(global, s_auto, 16); __syncthreads();
            if (T == 0 && global[3] != 53) emu::stop("value"))},
    // Atomics race with other accesses only.
    {"atomics", nullptr, KERNEL(atomicAdd(s, 1u); atomicMax(s + 1, T); __syncthreads(); if (s[1] != 0xCDCDCDCDu) emu::stop("value"))},
    {"atomic and load", "read/atomic", KERNEL(if (T) atomicAdd(s, 1u); else sink = s[0])},
    {"atomic, shuffle, store", "write atomic", KERNEL(if (T % 32 != 1) atomicAdd(s, 1u); swap_lanes(); if (T == 1) s[0] = 0)},
    // What is not the block's shared memory.
    {"global memory and the stack", nullptr, KERNEL(volatile uint32_t mine = T; global[0] = mine; sink = global[0])},
};

/* Its exit status or signal, and what it says. */
template <class F>
int child(F body, std::string& said) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) abort();
  const pid_t pid = fork();
  if (pid == 0) {
    dup2(ends[1], 2);
    prctl(PR_SET_DUMPABLE, 0);  // no core files
    body();
    _exit(0);
  }
  close(ends[1]);
  char part[512];
  said.clear();
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}

template <class K>
void run(uint64_t seed, K kernel) {
  emu::shared_static_clear();
  emu::shared_region(region, sizeof region);
  emu::shared_static(s_reg, sizeof s_reg);
  emu::B.rng = seed;
  emu::run_grid(3, kThreads, kSmem, kernel);
}

/* "read write" of "a data race ...: no barrier orders this read (code 0x1) and the write (code 0x2) by thread 3". */
std::string pair(const std::string& said) {
  const char *race = "a data race in shared memory at byte ", *mine = "no barrier orders this ", *other = " and the ";
  const size_t a = said.find(mine), b = said.find(other);
  if (said.find(race) == std::string::npos || a == std::string::npos || b == std::string::npos) return said;
  const auto word = [&](size_t at) { return said.substr(at, said.find(' ', at) - at); };
  return word(a + strlen(mine)) + " " + word(b + strlen(other));
}

bool matches(const std::string& got, std::string want) {
  const size_t both = want.find('/');
  if (both == std::string::npos) return got == want;
  const std::string a = want.substr(0, both), b = want.substr(both + 1);
  return got == a + " " + b || got == b + " " + a;
}

/* Kernels drawn at random against the definition: two accesses to a byte, of two threads, one of them no read and not both
 * atomic, with no barrier of the block and no __syncwarp of their common warp in between. */
struct Step { uint32_t kind, at, bytes; };  // 0 nothing, 1 load, 2 store, 3 atomic
constexpr uint32_t kRounds = 6;
struct Random {
  Step step[kRounds][kThreads] = {};
  uint32_t end[kRounds][2] = {};  // of each warp: 0 shuffle, 1 __syncwarp, 2 __syncthreads, which both warps have
  explicit Random(uint32_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull | 1;
    const auto draw = [&](uint32_t n) { return x ^= x << 13, x ^= x >> 7, x ^= x << 17, uint32_t((x >> 32) % n); };
    for (uint32_t r = 0; r < kRounds; r++) {
      for (uint32_t i = 0; i < 2; i++) {
        const uint32_t kind = draw(8), bytes = kind == 0 ? 4 : 1u << draw(3);
        step[r][draw(2) * 32 + draw(4)] = {kind == 0 ? 3u : kind < 5 ? 1u : 2u, draw(32 / bytes) * bytes, bytes};
      }
      if (draw(3) == 0)
        end[r][0] = end[r][1] = 2;
      else
        end[r][0] = draw(2), end[r][1] = draw(2);
    }
  }
  bool races() const {
    for (uint32_t r = 0; r < kRounds; r++)
      for (uint32_t q = r; q < kRounds; q++)
        for (uint32_t t = 0; t < kThreads; t++)
          for (uint32_t u = 0; u < kThreads; u++) {
            const Step &a = step[r][t], &b = step[q][u];
            if (t == u || !a.kind || !b.kind || a.at + a.bytes <= b.at || b.at + b.bytes <= a.at) continue;
            if ((a.kind == 1 && b.kind == 1) || (a.kind == 3 && b.kind == 3)) continue;
            bool ordered = false;
            for (uint32_t i = r; i < q; i++) ordered |= end[i][0] == 2 || (t / 32 == u / 32 && end[i][t / 32] == 1);
            if (!ordered) return true;
          }
    return false;
  }
  void operator()() const {
    for (uint32_t r = 0; r < kRounds; r++) {
      const Step& a = step[r][T];
      uint8_t* p = region + a.at;
      if (a.kind == 3) atomicAdd((uint32_t*)p, 1u);
      if (a.kind == 1) sink = a.bytes == 1 ? *p : a.bytes == 2 ? *(uint16_t*)p : *(uint32_t*)p;
      if (a.kind == 2 && a.bytes == 1) *p = 1;
      if (a.kind == 2 && a.bytes == 2) *(uint16_t*)p = 1;
      if (a.kind == 2 && a.bytes == 4) *(uint32_t*)p = 1;
      const uint32_t how = end[r][T / 32];
      if (how == 0) swap_lanes();
      if (how == 1) __syncwarp();
      if (how == 2) __syncthreads();
    }
  }
};
}  // namespace

int main() {
  emu::require_build();
#ifdef CUDA_EMU_SHARED_RACES
  const bool checks = true;
  const auto checked = [] { return emu::shared_accesses_checked(); };
#else
  const bool checks = false;
  const auto checked = [] { return 0; };
#endif
  uint32_t wrong = 0, stopped = 0, ran = 0;
  std::string said;
  const auto judge = [&](const char* name, uint64_t seed, const char* want, auto kernel) {
    if (!checks) want = nullptr;
    const int rc = child([&] {
      run(seed, kernel);
      if (checks && checked() == 0) emu::stop("nothing was checked");
    }, said);
    const bool ok = want ? rc == -SIGABRT && matches(pair(said), want) : rc == 0 && said.empty();
    if (!ok) fprintf(stderr, "%s, seed %u: %d %s\n", name, unsigned(seed), rc, said.c_str());
    wrong += !ok, stopped += want != nullptr, ran += !want;
  };
  for (const Case& c : kCases)
    for (uint64_t seed = 1; seed <= 8; seed++)
      if (strcmp(c.name, "global memory and the stack")) judge(c.name, seed, c.stops, c.kernel);
  // Shared memory that the kernel does not touch, and accesses that are none of a lane, count as nothing. Each launch counts anew.
  if (child([&] {
        run(1, [] { s[T] = T; });
        if (checks && checked() != 3 * kThreads) _exit(1);
        run(1, kCases[sizeof kCases / sizeof *kCases - 1].kernel);
        _exit(checked() != 0);
      }, said)) wrong++;

  uint32_t races = 0;
  for (uint32_t i = 1; i <= 600; i++) {
    const Random kernel(i);
    const bool race = checks && kernel.races();
    races += race;
    const int rc = child([&] { run(i, [&] { kernel(); }); }, said);
    if (race ? rc != -SIGABRT || pair(said) == said : rc != 0 || !said.empty()) {
      fprintf(stderr, "random kernel %u, race %d: %d %s\n", i, race, rc, said.c_str());
      wrong++;
    }
  }
  printf("%u launches stopped, %u ran, %u of %u random kernels were to stop, %u wrong\n", stopped, ran, races, 600u, wrong);
  return wrong || (checks && (races < 150 || races > 450));
}
