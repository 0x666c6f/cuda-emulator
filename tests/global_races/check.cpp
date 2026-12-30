// SPDX-License-Identifier: Apache-2.0
// Functional CPU race-detector controls. No CUDA runtime, GPU or physical race certification.
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <string>

#define CUDA_EMU_ATOMIC_ADD_U32
#include "api.h"
#include "cuda_builtins.h"
#include "shared_races.h"

namespace emu { void races_warp_mask(uint32_t, uint32_t); }
extern "C" void notify_write1(void*) asm("__tsan_write1"); // the compiler's call before a store of one byte
namespace {
alignas(128) uint8_t shared_bytes[4096 + 64];
alignas(128) uint32_t g[128], unregistered[128];
volatile uint32_t sink;
#define T threadIdx.x
#define BX blockIdx.x

// A synthetic scheduler rendezvous: all lanes yield at a warp instruction, but only the declared lanes' clocks
// join. This is a unit test of the race check's masked-barrier hook, not of __syncwarp's participation logic.
void partial01(emu::Lane* const[32]) { emu::races_warp_mask(0, 3); }
void partial12(emu::Lane* const[32]) { emu::races_warp_mask(0, 6); }
void partial23(emu::Lane* const[32]) { emu::races_warp_mask(0, 12); }
void meet(emu::WarpFn fn) { emu::warp_op(fn, nullptr, 0); }

struct Case { const char* name; const char* error; uint32_t blocks; void (*kernel)(); };
const Case cases[] = {
    {"unique bytes", nullptr, 2, [] { ((uint8_t*)g)[BX * 64 + T] = uint8_t(T); }},
    {"two overlapping writes", "data race in global memory at byte 3", 1, [] {
      if (T == 0) g[0] = 0x1234;
      if (T == 1) ((uint8_t*)g)[3] = 0;
    }},
    {"overlapping read and write", "data race in global memory at byte 2", 1, [] {
      if (T == 0) g[0] = 9;
      if (T == 1) sink = ((uint8_t*)g)[2];
    }},
    {"read-read", nullptr, 2, [] { sink = g[0]; }},
    {"same thread accesses", nullptr, 1, [] { g[T] = 12; sink = g[T]; g[T] = 13; }},
    {"block barrier orders global", nullptr, 1, [] { g[T] = T; __syncthreads(); sink = g[T ^ 32]; }},
    {"warp barrier orders global", nullptr, 1, [] { g[T] = T; __syncwarp(); sink = g[T ^ 1]; }},
    {"different warp not ordered", "data race in global memory", 1, [] { g[T] = T; __syncwarp(); sink = g[T ^ 32]; }},
    {"block serial execution is not sync", "data race in global memory", 2, [] { if (T == 0) g[0] = 5; }},
    {"block barrier does not order CTAs", "data race in global memory", 2, [] {
      if (!T && !BX) g[0] = 1;
      __syncthreads();
      if (!T && BX) sink = g[0];
    }},
    {"opposite block read and write", "data race in global memory", 2, [] {
      if (!T && !BX) sink = g[0];
      if (!T && BX) g[0] = 1;
    }},
    {"relaxed atomic same object", nullptr, 2, [] { atomicAdd(g, 1u); }},
    {"plain read versus atomic", "data race in global memory", 1, [] { if (!T) atomicAdd(g, 1u); if (T == 1) sink = g[0]; }},
    {"atomic read and ordinary read", nullptr, 1, [] {
      if (!T) sink = __atomic_load_n(g, __ATOMIC_RELAXED);
      if (T == 1) sink = g[0];
    }},
    {"atomic flag not a fence", "data race in global memory", 1, [] {
      if (!T) { g[1] = 4; atomicAdd(g, 1u); }
      if (T == 1) { atomicAdd(g, 1u); sink = g[1]; }
    }},
    {"mixed atomic objects", "data race in global memory", 1, [] {
      if (!T) atomicAdd(g, 1u);
      if (T == 1) sink = __atomic_load_n((uint8_t*)g + 1, __ATOMIC_RELAXED);
    }},
    {"acquire of nothing released", "data race in global memory", 1, [] {
      if (!T) g[1] = 4, __atomic_store_n(g, 1u, __ATOMIC_RELAXED);
      if (T == 1) sink = __atomic_load_n(g, __ATOMIC_ACQUIRE), sink = g[1];
    }},
    {"masked transitive ordering", nullptr, 1, [] {
      if (T >= 32) return;
      if (T == 0) g[0] = 555;
      meet(partial01); meet(partial12); meet(partial23);
      if (T == 3 && g[0] != 555) emu::stop("value");
    }},
    {"masked nonmember not ordered", "data race in global memory", 1, [] {
      if (T >= 32) return;
      if (T == 0) g[0] = 555;
      meet(partial01); meet(partial23);
      if (T == 3) sink = g[0];
    }},
    {"masked shared transitive ordering", nullptr, 1, [] {
      if (T >= 32) return;
      if (T == 0) shared_bytes[0] = 42;
      meet(partial01); meet(partial12);
      if (T == 2 && shared_bytes[0] != 42) emu::stop("value");
    }},
    {"masked independent reader not dropped", "data race in global memory", 1, [] {
      if (T >= 32) return;
      if (T == 0 || T == 1 || T == 2) sink = g[0];
      meet(partial01);
      if (T == 0) g[0] = 42; // ordered with reader 1 but not 2
    }},
    {"real masked transitive ordering", nullptr, 1, [] {
      if (T >= 32) return;
      if (T == 0) g[0] = 555;
      if (T <= 1) __syncwarp(3);
      if (T == 1 || T == 2) __syncwarp(6);
      if (T == 2 || T == 3) __syncwarp(12);
      if (T == 3 && g[0] != 555) emu::stop("value");
    }},
    {"real masked nonmember not ordered", "data race in global memory", 1, [] {
      if (T >= 32) return;
      if (T == 0) g[0] = 555;
      if (T <= 1) __syncwarp(3);
      if (T == 2 || T == 3) __syncwarp(12);
      if (T == 3) sink = g[0];
    }},
    {"real masked independent reader not dropped", "data race in global memory", 1, [] {
      if (T >= 32) return;
      if (T <= 2) sink = g[0];
      if (T <= 1) __syncwarp(3);
      if (!T) g[0] = 42;
    }},
    {"full to partial to full", nullptr, 1, [] {
      if (T >= 32) return;
      if (T == 0) g[0] = 11;
      __syncwarp();
      if (T == 0) g[1] = 22;
      if (T <= 1) __syncwarp(3);
      if (T == 1 || T == 2) __syncwarp(6);
      if (T == 2 && (g[0] != 11 || g[1] != 22)) emu::stop("value");
      __syncwarp();
      if (T == 31 && g[1] != 22) emu::stop("value");
    }},
    {"partial to block to partial", nullptr, 1, [] {
      if (T == 0) g[0] = 33;
      if (T <= 1) __syncwarp(3);
      __syncthreads();
      if (T == 32) {
        if (g[0] != 33) emu::stop("value");
        g[1] = 44;
      }
      if (T == 32 || T == 33) __syncwarp(3);
      if (T == 33 && (g[0] != 33 || g[1] != 44)) emu::stop("value");
    }},
    {"unregistered global and private stack ignored", nullptr, 1, [] {
      volatile uint32_t local = T; unregistered[0] = local; sink = unregistered[0];
    }},
};

// A child exits after its first result so abort tests do not hide later cases.
template <class F> bool judge(const char* name, const char* error, F body) {
  int fd[2];
  if (pipe(fd) != 0) return false;
  pid_t pid = fork();
  if (pid < 0) return false;
  if (pid == 0) {
    close(fd[0]);
    dup2(fd[1], 2); close(fd[1]);
    prctl(PR_SET_DUMPABLE, 0);
    body(); _exit(0);
  }
  close(fd[1]);
  std::string said;
  char chunk[1024];
  for (ssize_t n; (n = read(fd[0], chunk, sizeof chunk)) > 0;) said.append(chunk, n);
  close(fd[0]);
  int status;
  if (waitpid(pid, &status, 0) != pid) return false;
  bool ok = error ? WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.find(error) != std::string::npos
                  : WIFEXITED(status) && WEXITSTATUS(status) == 0 && said.empty();
  if (!ok) fprintf(stderr, "%s: status=%d, stderr=%s\n", name, status, said.c_str());
  return ok;
}
void prepare() {
  emu::shared_region(shared_bytes, sizeof shared_bytes);
  emu::clear_global_memory();
  memset(g, 0, sizeof g);
  emu::register_global_memory(g, sizeof g);
}
}

int main() {
  emu::require_build();
  unsigned passed = 0, failed = 0;
  const auto result = [&](bool ok) { if (ok) ++passed; else ++failed; };
  for (const char* order : {"ascending", "descending", "seeded:17"}) {
    if (setenv("CUDA_EMU_BLOCK_ORDER", order, 1)) return 2;
    for (uint32_t seed : {1u, 17u, 59u}) {
      for (const auto& c : cases) result(judge(c.name, c.error, [&] {
        prepare(); emu::B.rng = seed;
        emu::run_grid(c.blocks, 64, 64, c.kernel);
        if (strcmp(c.name, "unregistered global and private stack ignored") == 0) {
          if (emu::global_accesses_checked()) _exit(3);
        } else if (strcmp(c.name, "masked shared transitive ordering") && !emu::global_accesses_checked()) _exit(4);
        if (strcmp(c.name, "relaxed atomic same object") == 0 && g[0] != 128) _exit(5);
      }));
    }
  }
  result(judge("launch boundary resets global history", nullptr, [] {
    prepare();
    emu::run_grid(1, 64, 64, [] { if (T == 0) g[0] = 1; });
    if (!emu::global_accesses_checked()) _exit(6);
    emu::run_grid(1, 64, 64, [] { if (T == 1) g[0] = 2; });
    if (g[0] != 2 || !emu::global_accesses_checked()) _exit(7);
    emu::clear_global_memory();
    emu::run_grid(1, 64, 64, [] { g[0] = T; });
    if (emu::global_accesses_checked()) _exit(8);
  }));
  result(judge("adjacent registrations allowed", nullptr, [] {
    prepare(); emu::clear_global_memory();
    emu::register_global_memory(g, 4); emu::register_global_memory(g + 1, 4);
    emu::run_grid(1, 64, 64, [] { if (T < 2) g[T] = T; });
    if (emu::global_accesses_checked() != 2) _exit(9);
  }));
  result(judge("overlap registration rejected", "overlapping global memory registrations", [] {
    prepare(); emu::register_global_memory(g + 1, 4);
  }));
  result(judge("empty registration rejected", "invalid global memory registration", [] {
    prepare(); emu::register_global_memory(g, 0);
  }));
  result(judge("partial range access rejected", "crosses a registered global memory boundary", [] {
    prepare(); emu::clear_global_memory(); emu::register_global_memory(g, 3);
    emu::run_grid(1, 64, 64, [] { if (!T) g[0] = 42; });
  }));
  result(judge("shared and global overlap rejected", "overlaps the shared memory region", [] {
    prepare(); emu::register_global_memory(shared_bytes, 1);
    emu::run_grid(1, 64, 64, [] {});
  }));
  result(judge("registration from kernel rejected", "registration inside a kernel", [] {
    prepare(); emu::run_grid(1, 64, 64, [] { if (!T) emu::register_global_memory(unregistered, 4); });
  }));
  // A cp.async from bytes 16... of g. A write to its source before the wait is only announced, never made.
  uint8_t* const bytes = (uint8_t*)g;
  for (uint32_t width : {4u, 8u, 16u}) {
    const uint32_t last = 15 + width;
    char in_flight[256], race[64];
    snprintf(in_flight, sizeof in_flight, " changes the source of a cp.async in flight, in global memory at byte %u: 1 of its %u bytes, "
             "group 0; global registration 0 (block 0.0.0, thread 0, warp 0, lane 0)\n", last, width);
    snprintf(race, sizeof race, "a data race in global memory at byte %u: ", last);
    result(judge("write to the source of a copy in flight", in_flight, [&] {
      prepare();
      emu::run_grid(1, 64, 64, [&] {
        if (T) return;
        emu::copy_async(shared_bytes + 32, bytes + 16, width);
        emu::copies_commit();
        notify_write1(bytes + last);
        _exit(10);
      });
    }));
    for (uint32_t at : {15u, 16 + width, last}) result(judge("write beside the source, or after the wait", nullptr, [&] {
      prepare();
      emu::run_grid(1, 64, 64, [&] {
        if (T) return;
        emu::copy_async(shared_bytes + 32, bytes + 16, width);
        emu::copies_commit();
        if (at != last) bytes[at] = 0xe7;
        emu::copies_wait<0>();
        if (at == last) bytes[at] = 0xe7;
      });
      if (bytes[at] != 0xe7 || emu::global_accesses_checked() != 2) _exit(11); // the write, and the copy's read at the wait
    }));
    result(judge("writes by two lanes without a copy", race, [&] {
      prepare();
      emu::run_grid(1, 64, 64, [&] { if (T < 2) notify_write1(bytes + last); });
    }));
  }
  result(judge("only the copies still in flight count", " in global memory at byte 32: 1 of its 4 bytes, group 1; "
               "global registration 0 (block 0.0.0, thread 37, warp 1, lane 5)\n", [&] {
    prepare();
    emu::run_grid(1, 64, 64, [&] {
      if (T != 37) return;
      emu::copy_async(shared_bytes, bytes + 16, 4);
      emu::copies_commit();
      emu::copy_async(shared_bytes + 4, bytes + 32, 4);
      emu::copies_commit();
      emu::copies_wait<1>();
      bytes[16] = 0xe7;
      notify_write1(bytes + 32);
      _exit(12);
    });
  }));
  printf("global race and mask-clock controls: %u passed, %u failed\n", passed, failed);
  return failed != 0;
}
