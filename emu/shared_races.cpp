/* shared_races.cpp — finds two accesses to a byte of the launch's shared memory that nothing orders.
 *
 * Only in a program that links sparkplug::cuda_emulator_races: it replaces memcpy, memmove and memset there. An access comes
 * before another one if the same thread makes both, if the block passed a barrier in between, or if both are of one
 * warp and it passed a __syncwarp in between. Shuffles, ballots, ldmatrix and mma wait for the warp here, and order
 * nothing: CUDA promises no more. So the answer does not depend on which lane or warp happened to run first. */
#include "shared_races.h"

#include <link.h>

#define SPARKPLUG_EMU_NO_KERNEL
#include "cuda_emu.h"

/* The marks of the files that were not compiled for the check, what the trial stores of the others write, and a
 * function of the compiler's own runtime. */
extern "C" __attribute__((weak, visibility("hidden"))) const char __start_emu_unchecked[], __stop_emu_unchecked[];
extern "C" __attribute__((weak, visibility("hidden"))) const volatile char __start_emu_checked[], __stop_emu_checked[];
extern "C" __attribute__((weak)) void __tsan_acquire(void*);

namespace emu {
namespace {

enum Kind { READ, WRITE, ATOMIC };
struct Access {
  uint64_t when = 0; /* 0: none */
  uint32_t thread = 0;
  uint32_t row = 0; /* an ldmatrix, which has no address in the kernel's code */
  uintptr_t code = 0;
};
/* Of the reads since the last write, two answer for all: of two warps if there are, else the last ones of two lanes. The
 * same holds for atomics, which do not race among themselves. */
struct Byte {
  Access write, reads[2], atomics[2];
};

struct State {
  std::vector<Byte> bytes;
  std::vector<uint64_t> warps; /* when each warp last passed a __syncwarp */
  uint64_t now = 1, block = 0, checked = 0;
};
thread_local State S;

/* The trial store of a file compiled for the check, until it arrives, and whether one did not. */
const volatile void* trial = nullptr;
bool silent = false;

bool ordered(const Access& a, uint32_t thread) {
  return a.when <= S.block || a.thread == thread || (a.thread / 32u == thread / 32u && a.when <= S.warps[thread / 32u]);
}

void keep(Access (&a)[2], const Access& n) {
  const auto other = [&](const Access& x) { return x.when > S.block && x.thread / 32u != n.thread / 32u; };
  if (other(a[0]) || (!other(a[1]) && a[0].thread != n.thread)) a[1] = a[0];
  a[0] = n;
}

struct Place {
  uintptr_t code, file;
};
int place(dl_phdr_info* object, size_t, void* out) {
  Place& p = *(Place*)out;
  for (int i = 0; i < object->dlpi_phnum; i++) {
    const auto& h = object->dlpi_phdr[i];
    if (h.p_type == PT_LOAD && p.code - (object->dlpi_addr + h.p_vaddr) < h.p_memsz) p.file = p.code - object->dlpi_addr;
  }
  return p.file != 0;
}

/* "write (code 0x1234)", as addr2line takes it. */
void name(char (&text)[48], Kind kind, const Access& a) {
  Place p{a.code, 0};
  dl_iterate_phdr(place, &p);
  if (a.row)
    snprintf(text, sizeof text, "ldmatrix");
  else
    snprintf(text, sizeof text, "%s (code 0x%llx)", kind == READ ? "read" : kind == WRITE ? "write" : "atomic", (unsigned long long)p.file);
}

[[noreturn]] void race(size_t at, Kind kind, const Access& now, Kind before, const Access& a) {
  char mine[48], other[48], text[256];
  name(mine, kind, now);
  name(other, before, a);
  snprintf(text, sizeof text, "a data race in shared memory at byte %llu: no barrier orders this %s and the %s by thread %u",
           (unsigned long long)at, mine, other, a.thread);
  stop(text);
}

void check(uint32_t thread, const void* p, size_t n, Kind kind, uintptr_t code, bool row = false) {
  const uintptr_t sm = (uintptr_t)B.sm, from = (uintptr_t)p;
  if (n == 0 || from >= sm + B.sm_size || from + n <= sm) return;
  const size_t first = from < sm ? 0 : from - sm, end = from + n - sm < B.sm_size ? from + n - sm : B.sm_size;
  const Access now{S.now, thread, row, code};
  for (size_t i = first; i < end; i++) {
    Byte& b = S.bytes[i];
    if (!ordered(b.write, thread)) race(i, kind, now, WRITE, b.write);
    if (kind != ATOMIC)
      for (const Access& a : b.atomics)
        if (!ordered(a, thread)) race(i, kind, now, ATOMIC, a);
    if (kind != READ)
      for (const Access& a : b.reads)
        if (!ordered(a, thread)) race(i, kind, now, READ, a);
    if (kind == WRITE)
      b = Byte{now, {}, {}};
    else
      keep(kind == READ ? b.reads : b.atomics, now);
  }
}

/* Of the running thread. The scheduler, the launcher and what a warp instruction does itself are no accesses of a lane. */
inline void access(const void* p, size_t n, Kind kind, const void* code) {
  if (B.cur && B.cur->state == RUN) check(B.cur->tid.x, p, n, kind, (uintptr_t)code - 1);
}
/* The same from a file compiled for the check. */
inline void compiled(const void* p, size_t n, Kind kind, const void* code) {
  if (!B.cur && p == trial) trial = nullptr;
  if (B.cur && B.cur->state == RUN && (uintptr_t)p - (uintptr_t)B.sm < B.sm_size) ++S.checked;
  access(p, n, kind, code);
}

}  // namespace

uint64_t shared_accesses_checked() { return S.checked; }
void races_expect(const volatile char* p) { trial = p; }
void races_arrived() {
  if (trial) silent = true;
  trial = nullptr;
}

/* The scheduler's calls, weak there. A launch starts: */
void races_launch() {
  if (__tsan_acquire) stop("the race check does not work with -fsanitize=thread given to the linker");
  if (silent) stop("the compiler does not report the accesses of a file to the race check, as with -flto");
  for (const volatile char* p = __start_emu_checked; p != __stop_emu_checked; p++)
    if (!*p) stop("a launch before the race check has tried every file of the program");
  if (&__start_emu_unchecked[0] != &__stop_emu_unchecked[0]) stop("a file of this program was not compiled for the race check it links");
  if (S.bytes.size() < B.sm_size) S.bytes.resize(B.sm_size);
  if (S.warps.size() < B.dims.x / 32u) S.warps.resize(B.dims.x / 32u);
  S.checked = 0;
}
/* A block starts, or all its threads passed a barrier. */
void races_block() { S.block = S.now++; }
void races_warp(uint32_t warp) { S.warps[warp] = S.now++; }
/* cp.async, where it is issued and where the thread waits. The compiler may write its 16 bytes without a call. */
void races_store(const void* p, size_t n) { access(p, n, WRITE, __builtin_return_address(0)); }
/* Each lane reads the row it gives the address of. */
void races_rows(Fiber* const lanes[32]) {
  for (uint32_t i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, lanes[i]->lane.in, 8);
    B.cur = lanes[i];
    check(lanes[i]->tid.x, (const void*)(uintptr_t)p, 16, READ, 0, true);
  }
}

}  // namespace emu

/* ---- what the compiler calls ------------------------------------------------------------------------------ */

#define CODE __builtin_return_address(0)
#define ACCESS(n)                                                                              \
  void __tsan_read##n(void* p) { emu::compiled(p, n, emu::READ, CODE); }                       \
  void __tsan_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }                     \
  void __tsan_unaligned_read##n(void* p) { emu::compiled(p, n, emu::READ, CODE); }             \
  void __tsan_unaligned_write##n(void* p) { emu::compiled(p, n, emu::WRITE, CODE); }
/* The atomics of cuda_builtins.h, and the load of a static variable's guard. A file with another atomic does not link. */
#define LOAD(bits)                                                                             \
  uint##bits##_t __tsan_atomic##bits##_load(const volatile uint##bits##_t* p, int) {           \
    emu::compiled((const void*)p, bits / 8, emu::ATOMIC, CODE);                                \
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);                                               \
  }
#define UPDATE(op)                                                                             \
  uint32_t __tsan_atomic32_fetch_##op(volatile uint32_t* p, uint32_t v, int) {                 \
    emu::compiled((const void*)p, 4, emu::ATOMIC, CODE);                                       \
    return __atomic_fetch_##op(p, v, __ATOMIC_SEQ_CST);                                        \
  }

extern "C" {
void __tsan_init() {}
void __tsan_func_entry(void*) {}
void __tsan_func_exit() {}
void __tsan_vptr_update(void**, void*) {}
void __tsan_vptr_read(void**) {}
ACCESS(1)
ACCESS(2)
ACCESS(4)
ACCESS(8)
ACCESS(16)
void __tsan_read_range(void* p, size_t n) { emu::compiled(p, n, emu::READ, CODE); }
void __tsan_write_range(void* p, size_t n) { emu::compiled(p, n, emu::WRITE, CODE); }
UPDATE(add)
UPDATE(or)
UPDATE(and)
LOAD(8)
LOAD(32)
LOAD(64)
int __tsan_atomic32_compare_exchange_strong(volatile uint32_t* p, uint32_t* old, uint32_t v, int, int) {
  emu::compiled((const void*)p, 4, emu::ATOMIC, CODE);
  return __atomic_compare_exchange_n(p, old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

/* The compiler makes no such call for these three, so the program gets them from here. The options of the library keep it from
 * writing a copy of a fixed size without a call. */
void* __memmove_chk(void*, const void*, size_t, size_t);
void* __memset_chk(void*, int, size_t, size_t);
static void* (*volatile const libc_move)(void*, const void*, size_t, size_t) = __memmove_chk;
static void* (*volatile const libc_set)(void*, int, size_t, size_t) = __memset_chk;
void* memmove(void* to, const void* from, size_t n) noexcept {
  emu::access(from, n, emu::READ, CODE);
  emu::access(to, n, emu::WRITE, CODE);
  return libc_move(to, from, n, SIZE_MAX);
}
void* memcpy(void* __restrict to, const void* __restrict from, size_t n) noexcept {
  emu::access(from, n, emu::READ, CODE);
  emu::access(to, n, emu::WRITE, CODE);
  return libc_move(to, from, n, SIZE_MAX);
}
void* memset(void* to, int v, size_t n) noexcept {
  emu::access(to, n, emu::WRITE, CODE);
  return libc_set(to, v, n, SIZE_MAX);
}
}
