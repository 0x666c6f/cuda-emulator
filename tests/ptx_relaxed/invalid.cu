// SPDX-License-Identifier: Apache-2.0
// Emulator only. No faulting address or invalid call goes to hardware.
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "words.h"
#ifndef NO_ATOMICS
#define CUDA_EMU_ATOMICS
#endif
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"

namespace {
alignas(128) U global[32];
alignas(128) thread_local U scratch[2048];
U effect(U* p) { std::_Exit(73); return *p; }
U* once(U* p, U& visits) { ++visits; return p; }

void clash(int n, int row) {
  // A persistent mapping lets the parent verify a rejected update made
  // no partial write even though the simulator terminates the child.
  int fd = open("shared.bin", O_RDWR);
  if (fd < 0) std::exit(4);
  void* p = mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED || close(fd)) std::exit(5);
  emu::shared_region(p, 8192);
  auto t = make_input(U(row)).fp;
  if (!distinct(L(t.before), L(t.operand))) std::exit(6);
  L v = L(t.operand);
  double arg;
  std::memcpy(&arg, &v, sizeof(v));
  double old = 0;
  emu::run_grid(dim3(1), dim3(32), 128, [&] {
    if (threadIdx.x) return;
    const L initial = L(t.before);
    std::memcpy(p, &initial, sizeof(initial));
    // Capture after the launch has filled its own guard bytes.
    std::memcpy(static_cast<unsigned char*>(p) + 8192, p, 8192);
    switch (n) {
      case 0: asm volatile("atom.add.relaxed.cta.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(arg) : "memory"); break;
      case 1: asm volatile("atom.add.relaxed.cluster.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(arg) : "memory"); break;
      case 2: asm volatile("atom.add.relaxed.gpu.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(arg) : "memory"); break;
      case 3: asm volatile("atom.add.relaxed.sys.f64 %0, [%1], %2;" : "=d"(old) : "l"(p), "d"(arg) : "memory"); break;
    }
  });
  L word, was;
  std::memcpy(&word, p, sizeof(word));
  std::memcpy(&was, &old, sizeof(was));
  std::printf("%016llx %016llx\n", static_cast<unsigned long long>(word), static_cast<unsigned long long>(was));
  std::exit(0);
}

void access(int n) {
  U old = 0, value = 0x32842381u, visits = 0;
  U128 wide = ~U128(0);
  U* word = global;
  if (n == 0) word = nullptr;
  if (n == 1) word = reinterpret_cast<U*>(uintptr_t(global) + 1);
  if (n == 2) word = scratch + 16;
  if (n == 3) { word = scratch + 15; *word = 0; }
  if (n == 4) word = &visits;
  if (n == 5 || n == 6) {
    emu::ptx::Region r(emu::ptx::Space::parameter, word, sizeof(U));
    if (n == 5) asm volatile("st.relaxed.sys.b32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
    else asm volatile("ld.relaxed.gpu.b32 %0, [%1];" : "=r"(old) : "l"(word) : "memory");
    if (n == 6 && old == 0) return;
  } else if (n == 7) {
    emu::ptx::Region r(emu::ptx::Space::global, word, 15);
    asm volatile("st.relaxed.cluster.b128 [%0], %1;" :: "l"(word), "q"(wide) : "memory");
  } else if (n == 8) {
    asm volatile("atom.add.relaxed.cta.s32 %0, [%1], %2;" : "=r"(old) : "l"(once(word, visits)), "r"(value) : "memory");
    if (visits == 1 && *word == value && !old) return;
  } else if (n == 9) {
    asm volatile("atom.exch.relaxed.sys.b32 %0, [%1], %0;" : "+r"(value) : "l"(word) : "memory");
    if (*word == 0x32842381u && !value) return;
  } else if (n == 10) {
    asm volatile("atom.add.release.acquire.gpu.u32 %0, [%1], %2;" : "=r"(old) : "l"(word), "r"(effect(word)) : "memory");
  } else if (n == 11) {
    asm volatile("red.and.relaxed.cta.b32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
  } else if (n == 12) {
    asm volatile("atom.cas.relaxed.gpu.b128 %0, [%1], %0, %0;" : "+q"(wide) : "l"(word) : "memory");
    if (wide == U128(0)) return;  // the comparison with zeros failed and returned them
  } else if (n == 13) {
    asm volatile("ld.relaxed.sys.b128 %0, [%1];" : "=q"(wide) : "l"(word) : "memory");
  } else if (n == 14) {
    asm volatile("st.relaxed.cta.b32 [%0], %1;" :: "l"(word), "r"(value) : "memory");
    if (*word == value) return;
  } else if (n == 15) {
    emu::ptx::Region r(emu::ptx::Space::constant, word, 4);
    asm volatile("atom.cas.relaxed.cluster.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(word), "r"(old), "r"(value) : "memory");
  } else {
    asm volatile("atom.or.relaxed.gpu.b32 %0, [%1], %2;" : "=r"(old) : "l"(word), "r"(value) : "memory");
    if (n == 3 && !old && *word == value) return;
  }
  std::exit(8);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 3) clash(std::atoi(argv[1]), std::atoi(argv[2]));
  if (argc != 2) return 1;
  int n = std::atoi(argv[1]);
  if (n == 16) access(n);
  emu::shared_region(scratch, sizeof(scratch));
  if (n == 11 || n == 13) {
    emu::weights(global, sizeof(global));
  }
  emu::run_grid(dim3(1), dim3(32), 64, [&] { if (!threadIdx.x) access(n); });
  std::puts("ok");
}
