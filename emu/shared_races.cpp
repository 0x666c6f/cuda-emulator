/* shared_races.cpp — finds two accesses to a byte of the launch's shared memory that nothing orders.
 *
 * Only in a program that links cuda_emulator::races: it replaces memcpy, memmove and memset there. An access comes
 * before another one if the same thread makes both, if the block passed a barrier in between, or if both are of one
 * warp and it passed a __syncwarp in between. Shuffles, ballots, ldmatrix and mma wait for the warp here, and order
 * nothing: CUDA promises no more. So the answer does not depend on which lane or warp happened to run first. */
#include "shared_races.h"

#include <link.h>

#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

/* The marks of the files that were not compiled for the check, what the trial stores of the others write, and a
 * function of the compiler's own runtime. */
extern "C" __attribute__((weak, visibility("hidden"))) const char __start_emu_unchecked[], __stop_emu_unchecked[];
extern "C" __attribute__((weak, visibility("hidden"))) const volatile char __start_emu_checked[], __stop_emu_checked[];
extern "C" __attribute__((weak)) void __tsan_acquire(void*);
extern "C" void* __tls_get_addr(size_t ti[2]);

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

struct StaticShadow {
  uintptr_t base = 0;
  size_t size = 0;
  std::vector<Byte> bytes;
};

struct AsyncFlight {
  uint64_t slot = 0;
  uint32_t thread = 0;
  uint32_t group = 0;
  uintptr_t start = 0;
  uintptr_t end = 0;
  uintptr_t code = 0;
};

struct SlotState {
  std::vector<Byte> bytes;
  std::vector<StaticShadow> statics;
  std::vector<uint64_t> warps; /* when each warp last passed a __syncwarp */
  uint64_t now = 1, block = 0;
};

struct State {
  std::vector<SlotState> slots;
  uintptr_t tls_base = 0;
  size_t tls_size = 0;
  std::vector<Byte> tls_bytes;
  std::vector<AsyncFlight> flights;
  uint64_t slot = 0;
  bool interleaved = false;
  uint64_t checked = 0;
};
thread_local State S;

/* The trial store of a file compiled for the check, until it arrives, and whether one did not. */
const volatile void* trial = nullptr;
bool silent = false;

SlotState& cur_slot() { return S.slots[S.slot]; }

void init_slot_state(uint64_t sid) {
  if (S.slots.size() <= sid) S.slots.resize(static_cast<size_t>(sid) + 1);
  SlotState& st = S.slots[static_cast<size_t>(sid)];
  st.bytes.assign(B.sm_size, {});
  st.warps.assign(B.dims.x / 32u, 0);
  st.statics.clear();
  const size_t nstat = static_shared_count();
  st.statics.reserve(nstat);
  for (size_t i = 0; i < nstat; ++i) {
    void* base = nullptr;
    size_t sz = 0;
    if (static_shared_at(i, &base, &sz)) st.statics.push_back({reinterpret_cast<uintptr_t>(base), sz, std::vector<Byte>(sz)});
  }
  st.now = 1;
  st.block = 0;
  if (!S.interleaved && S.tls_size) S.tls_bytes.assign(S.tls_size, {});
  size_t keep = 0;
  for (const AsyncFlight& f : S.flights)
    if (f.slot != sid) S.flights[keep++] = f;
  S.flights.resize(keep);
}

int find_tls(dl_phdr_info* info, size_t, void* out) {
  if (info->dlpi_name && info->dlpi_name[0] != '\0') return 0;
  for (int i = 0; i < info->dlpi_phnum; i++) {
    const auto& h = info->dlpi_phdr[i];
    if (h.p_type == PT_TLS && h.p_memsz > 0 && info->dlpi_tls_modid != 0) {
      size_t ti[2] = {info->dlpi_tls_modid, 0};
      auto* s = static_cast<State*>(out);
      s->tls_base = reinterpret_cast<uintptr_t>(__tls_get_addr(ti));
      s->tls_size = h.p_memsz;
      return 1;
    }
  }
  return 0;
}

bool in_range(uintptr_t a, uintptr_t base, size_t size) { return size != 0 && a >= base && a - base < size; }

bool is_static_region_byte(uintptr_t addr) {
  for (const StaticShadow& r : cur_slot().statics)
    if (in_range(addr, r.base, r.size)) return true;
  return false;
}

bool is_excluded_tls_byte(uintptr_t addr) {
  if (is_internal_tls_byte(addr)) return true;
  if (in_range(addr, reinterpret_cast<uintptr_t>(&S), sizeof(S))) return true;
  if (B.sm_cap && in_range(addr, reinterpret_cast<uintptr_t>(B.sm), B.sm_cap)) return true;
  return is_static_region_byte(addr);
}

bool intersects_checked(uintptr_t from, size_t n) {
  if (n == 0) return false;
  const uintptr_t end = from > UINTPTR_MAX - n ? UINTPTR_MAX : from + n;
  const uintptr_t sm = reinterpret_cast<uintptr_t>(B.sm);
  if (B.sm_size && from < sm + B.sm_size && end > sm) return true;
  for (const StaticShadow& r : cur_slot().statics)
    if (from < r.base + r.size && end > r.base) return true;
  if (S.tls_size && from < S.tls_base + S.tls_size && end > S.tls_base) {
    const uintptr_t lo = from < S.tls_base ? S.tls_base : from;
    const uintptr_t hi = end < S.tls_base + S.tls_size ? end : S.tls_base + S.tls_size;
    for (uintptr_t a = lo; a < hi; ++a)
      if (!is_excluded_tls_byte(a)) return true;
  }
  return false;
}

bool ordered(const Access& a, uint32_t thread) {
  const SlotState& st = cur_slot();
  return a.when <= st.block || a.thread == thread || (a.thread / 32u == thread / 32u && a.when <= st.warps[thread / 32u]);
}

void keep(Access (&a)[2], const Access& n) {
  const SlotState& st = cur_slot();
  const auto other = [&](const Access& x) { return x.when > st.block && x.thread / 32u != n.thread / 32u; };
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

[[noreturn]] void race(size_t at, Kind kind, const Access& now, Kind before, const Access& a, const char* detail = "") {
  char mine[48], other[48], text[320];
  name(mine, kind, now);
  name(other, before, a);
  snprintf(text, sizeof text, "a data race in shared memory at byte %llu: no barrier orders this %s and the %s%s by thread %u",
           (unsigned long long)at, mine, other, detail, a.thread);
  stop(text);
}

void check_byte(Byte& b, size_t at, uint32_t thread, Kind kind, const Access& now) {
  if (!ordered(b.write, thread)) race(at, kind, now, WRITE, b.write);
  if (kind != ATOMIC)
    for (const Access& a : b.atomics)
      if (!ordered(a, thread)) race(at, kind, now, ATOMIC, a);
  if (kind != READ)
    for (const Access& a : b.reads)
      if (!ordered(a, thread)) race(at, kind, now, READ, a);
  if (kind == WRITE)
    b = Byte{now, {}, {}};
  else
    keep(kind == READ ? b.reads : b.atomics, now);
}

void check(uint32_t thread, const void* p, size_t n, Kind kind, uintptr_t code, bool row = false) {
  if (n == 0) return;
  SlotState& st = cur_slot();
  const uintptr_t from = reinterpret_cast<uintptr_t>(p);
  const uintptr_t end = from > UINTPTR_MAX - n ? UINTPTR_MAX : from + n;
  const Access now{st.now, thread, row, code};
  const uintptr_t sm = reinterpret_cast<uintptr_t>(B.sm);
  for (const AsyncFlight& f : S.flights) {
    if (f.slot == S.slot && f.thread != thread && from < f.end && end > f.start) {
      const uintptr_t hit = from > f.start ? from : f.start;
      const size_t at = (B.sm_size && in_range(hit, sm, B.sm_size)) ? static_cast<size_t>(hit - sm) : static_cast<size_t>(hit - f.start);
      race(at, kind, now, WRITE, Access{st.now, f.thread, 0, f.code}, " (in-flight cp.async)");
    }
  }
  if (B.sm_size && from < sm + B.sm_size && end > sm) {
    const size_t first = from < sm ? 0 : from - sm, stop_at = end - sm < B.sm_size ? end - sm : B.sm_size;
    for (size_t i = first; i < stop_at; i++) check_byte(st.bytes[i], i, thread, kind, now);
  }
  for (StaticShadow& r : st.statics) {
    if (from < r.base + r.size && end > r.base) {
      const size_t first = from < r.base ? 0 : from - r.base;
      const size_t stop_at = end - r.base < r.size ? end - r.base : r.size;
      for (size_t i = first; i < stop_at; i++) check_byte(r.bytes[i], i, thread, kind, now);
    }
  }
  if (S.tls_size && from < S.tls_base + S.tls_size && end > S.tls_base) {
    const uintptr_t lo = from < S.tls_base ? S.tls_base : from;
    const uintptr_t hi = end < S.tls_base + S.tls_size ? end : S.tls_base + S.tls_size;
    for (uintptr_t a = lo; a < hi; ++a) {
      if (is_excluded_tls_byte(a)) continue;
      if (S.interleaved) stop("unregistered static __shared__ accessed with interleaved blocks; call emu::shared_static");
      const size_t idx = static_cast<size_t>(a - S.tls_base);
      check_byte(S.tls_bytes[idx], idx, thread, kind, now);
    }
  }
}

/* Of the running thread. The scheduler, the launcher and what a warp instruction does itself are no accesses of a lane. */
inline void access(const void* p, size_t n, Kind kind, const void* code) {
  if (B.cur && B.cur->state == RUN) check(B.cur->tid.x, p, n, kind, (uintptr_t)code - 1);
}
/* The same from a file compiled for the check. */
inline void compiled(const void* p, size_t n, Kind kind, const void* code) {
  if (!B.cur && p == trial) trial = nullptr;
  if (B.cur && B.cur->state == RUN && intersects_checked(reinterpret_cast<uintptr_t>(p), n)) ++S.checked;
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
void races_interleaved(bool enabled) { S.interleaved = enabled; }
void races_slot(uint64_t sid, bool reset) {
  if (reset || S.slots.size() <= sid) init_slot_state(sid);
  S.slot = sid;
}
void races_launch() {
  if (__tsan_acquire) stop("the race check does not work with -fsanitize=thread given to the linker");
  if (silent) stop("the compiler does not report the accesses of a file to the race check, as with -flto");
  for (const volatile char* p = __start_emu_checked; p != __stop_emu_checked; p++)
    if (!*p) stop("a launch before the race check has tried every file of the program");
  if (&__start_emu_unchecked[0] != &__stop_emu_unchecked[0]) stop("a file of this program was not compiled for the race check it links");
  S.slots.clear();
  S.flights.clear();
  S.slot = 0;
  init_slot_state(0);
  if (!S.tls_size) dl_iterate_phdr(find_tls, &S);
  S.tls_bytes.assign(S.tls_size, {});
  S.checked = 0;
}
/* A block starts, or all its threads passed a barrier. */
void races_block() {
  SlotState& st = cur_slot();
  st.block = st.now++;
}
void races_warp(uint32_t warp) {
  SlotState& st = cur_slot();
  st.warps[warp] = st.now++;
}
/* cp.async, where it is issued and where the thread waits. The compiler may write its 16 bytes without a call. */
void races_store(const void* p, size_t n) { access(p, n, WRITE, __builtin_return_address(0)); }
void races_async_issue(const void* p, size_t n, uint32_t group) {
  if (!B.cur || B.cur->state != RUN || !n) return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(p);
  S.flights.push_back({S.slot, B.cur->tid.x, group, start, start + n, reinterpret_cast<uintptr_t>(__builtin_return_address(0)) - 1});
}
void races_async_wait(const void* p, uint32_t group) {
  if (!B.cur) return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(p);
  for (size_t i = 0; i < S.flights.size(); ++i) {
    if (S.flights[i].slot == S.slot && S.flights[i].thread == B.cur->tid.x && S.flights[i].group == group && S.flights[i].start == start) {
      S.flights.erase(S.flights.begin() + static_cast<ptrdiff_t>(i));
      return;
    }
  }
}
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
