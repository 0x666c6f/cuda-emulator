/* cuda_emu.cpp — the scheduler and scalar instruction exports. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

namespace emu {

thread_local Block B;
static thread_local std::vector<std::unique_ptr<Fiber>> fibers;
static thread_local std::function<void()> kernel;
static thread_local uint64_t launches = 0;

constexpr size_t kStack = 96u << 10;

[[noreturn]] void stop(const char* what) {
  const Fiber* f = B.cur;
  fprintf(stderr, "cuda_emu: %s (block %u.%u.%u, thread %u, warp %u, lane %u)\n", what, B.idx.x, B.idx.y, B.idx.z, f ? f->tid.x : 0u, f ? f->tid.x / 32u : 0u,
          f ? f->tid.x % 32u : 0u);
  fflush(stderr);
  abort();
}

struct CopySnap {
  const Fiber* fiber;
  const void* dst;
  uint32_t group;
  std::vector<uint8_t> data;
};
static thread_local std::vector<CopySnap> copy_snaps;

void copy_snap_push(const void* dst, const void* src, uint32_t bytes, uint32_t group) {
  CopySnap s{B.cur, dst, group, std::vector<uint8_t>(bytes)};
  if (bytes) memcpy(s.data.data(), src, bytes);
  copy_snaps.push_back(std::move(s));
}

bool copy_snap_pop(const void* dst, uint32_t group, std::vector<uint8_t>& out) {
  for (size_t i = 0; i < copy_snaps.size(); ++i) {
    if (copy_snaps[i].fiber == B.cur && copy_snaps[i].dst == dst && copy_snaps[i].group == group) {
      out = std::move(copy_snaps[i].data);
      copy_snaps.erase(copy_snaps.begin() + static_cast<ptrdiff_t>(i));
      return true;
    }
  }
  return false;
}

static void copy_snap_clear() { copy_snaps.clear(); }

/* A fiber's stack is reused by the next block: it runs a body, says so, and waits for the next one. */
static void fiber_main() {
  for (;;) {
    kernel();
    if (!B.cur->copies.empty()) stop("a thread ends with a cp.async it never waited for");
    yield(DONE);
  }
}

void yield(State s) {
  Fiber* f = B.cur;
  f->state = s;
  if (_setjmp(f->at) == 0) _longjmp(B.scheduler, 1);
}

static void resume(Fiber* f) {
  B.cur = f;
  f->state = RUN;
  if (_setjmp(B.scheduler) == 0) {
    if (f->started) _longjmp(f->at, 1);
    f->started = true;
    f->stack.reset(new char[kStack]);
    getcontext(&f->start);
    f->start.uc_stack.ss_sp = f->stack.get();
    f->start.uc_stack.ss_size = kStack;
    f->start.uc_link = nullptr;
    makecontext(&f->start, fiber_main, 0);
    setcontext(&f->start);
  }
  B.cur = nullptr;
}

/* In shared_races.cpp, and null in a program that does not link cuda_emulator::races. */
__attribute__((weak)) void races_launch();
__attribute__((weak)) void races_block();
__attribute__((weak)) void races_warp(uint32_t warp);
__attribute__((weak)) void races_rows(Fiber* const lanes[32]);

static uint32_t draw(uint32_t n) {
  B.rng ^= B.rng << 13;
  B.rng ^= B.rng >> 7;
  B.rng ^= B.rng << 17;
  return (uint32_t)((B.rng >> 32) % n);
}

/* Shadow only explicitly instrumented words. Ownership lasts one block. The publisher's
 * value survives a barrier, but earlier accesses can no longer conflict with later ones. */
namespace {
struct ScratchWord {
  uint32_t owner = UINT32_MAX;
  uint32_t readers = 0, writer = 0;
  uint64_t phase = 0;
};
thread_local std::vector<ScratchWord> scratch;
thread_local std::vector<uint64_t> phases;
}  // namespace

void scratch_access(const void* address, size_t width, bool store) {
  if (!B.cur || B.cur->state != RUN) stop("warp scratch outside a running lane");
  const uintptr_t offset = uintptr_t(address) - uintptr_t(B.sm);
  if ((width != 4 && (store || (width != 1 && width != 2))) || offset >= B.sm_size || width > B.sm_size - offset ||
      ((uintptr_t(address) | offset) & (width - 1)) != 0)
    stop("invalid warp scratch access");
  if (scratch.empty()) {
    scratch.resize((B.sm_size + 3) / 4);
    phases.assign(B.dims.x / 32, 1);
  }
  const uint32_t warp = B.cur->tid.x / 32, lane = 1u << (B.cur->tid.x % 32);
  ScratchWord& word = scratch[offset / 4];
  if (word.owner == UINT32_MAX) {
    if (!store) stop("uninitialized warp scratch");
    word.owner = warp;
  }
  if (word.owner != warp) stop("warp scratch used by another warp");
  if (word.phase != phases[warp]) {
    word.phase = phases[warp];
    word.readers = word.writer = 0;
  }
  if (word.writer & ~lane) stop("unordered warp scratch writer");
  if (store) {
    if (word.readers & ~lane) stop("warp scratch reused before peer reads complete");
    word.writer = lane;
  } else {
    word.readers |= lane;
  }
}

/* One warp until every lane is at a block barrier or done. */
static void run_warp(uint32_t w) {
  Fiber* f[32];
  for (uint32_t i = 0; i < 32; i++) f[i] = fibers[w * 32 + i].get();
  for (;;) {
    const uint32_t first = draw(32), step = 2u * draw(16) + 1u;
    for (uint32_t i = 0; i < 32; i++) {
      Fiber* g = f[(first + i * step) & 31u];
      if (g->state == RUN) resume(g);
    }
    uint32_t at = 0;
    for (uint32_t i = 0; i < 32; i++) at += f[i]->state == WARP;
    if (at == 0) return;
    for (uint32_t i = 0; i < 32; i++) {
      B.cur = f[i];
      if (f[i]->state != WARP) stop("a warp instruction this lane does not take part in");
      if (f[i]->fn != f[0]->fn) stop("the lanes of a warp are at different instructions");
    }
    Lane* lanes[32];
    for (uint32_t i = 0; i < 32; i++) lanes[i] = &f[i]->lane;
    if (races_rows && f[0]->fn == ldmatrix_warp) races_rows(f);
    f[0]->fn(lanes);
    // Operand exchange (including MMA) is not a shared-memory fence.
    if (f[0]->fn == sync_warp && !scratch.empty()) ++phases[w];
    if (races_warp && f[0]->fn == sync_warp) races_warp(w);
    for (uint32_t i = 0; i < 32; i++) f[i]->state = RUN;
    B.cur = nullptr;
  }
}

void shared_region(void* base, size_t capacity) {
  B.sm = (uint8_t*)base;
  B.sm_cap = capacity;
}

void weights(const void* base, size_t bytes) {
  B.weights = (const uint8_t*)base;
  B.weight_bytes = bytes;
}

/* A wait for the kernel before does not order an `.nc` load: of what a kernel wrote it can bring what was there before. */
void check_weight(const void* p, size_t bytes) {
  const uint8_t* q = (const uint8_t*)p;
  if (q < B.weights || q + bytes > B.weights + B.weight_bytes) stop("an __ldg of what is no weight: a kernel may have written it, and takes a plain load");
}

namespace {
/* A launch-local traversal. Never draw from the warp/lane stream. */
struct BlockOrder {
  bool reverse = false;
  uint64_t count = 0, mask = 0, next = 0, increment = 0;

  explicit BlockOrder(dim3 grid) {
    const char* mode = getenv("CUDA_EMU_BLOCK_ORDER");
    if (!mode || !strcmp(mode, "ascending")) return;
    if (!strcmp(mode, "descending")) {
      reverse = true;
      return;
    }
    if (strncmp(mode, "seeded:", 7) || !mode[7]) stop("invalid block order");
    uint64_t seed = 0;
    for (const char* p = mode + 7; *p; ++p) {
      if (*p < '0' || *p > '9') stop("invalid block order");
      seed = seed * 10 + (*p - '0');
      if (seed > UINT32_MAX) stop("invalid block order");
    }
    const uint64_t plane = uint64_t(grid.x) * grid.y;
    if (grid.z && plane > UINT64_MAX / grid.z) stop("too many blocks for seeded order");
    count = plane * grid.z;
    if (!count) return;
    while (mask < count - 1) mask = (mask << 1) | 1;
    next = (seed * 0x9E3779B97F4A7C15ull) & mask;
    increment = 2 * seed + 1;
  }

  uint3 index(dim3 grid, uint3 pos) {
    if (reverse) return {grid.x - 1 - pos.x, grid.y - 1 - pos.y, grid.z - 1 - pos.z};
    if (!count) return pos;
    // Odd increment and multiplier 1 mod 4 give a full cycle modulo mask + 1.
    // Skip padding above the grid. No array proportional to the block count.
    uint64_t i;
    do {
      i = next;
      next = (6364136223846793005ull * next + increment) & mask;
    } while (i >= count);
    return {uint32_t(i % grid.x), uint32_t(i / grid.x % grid.y), uint32_t(i / grid.x / grid.y)};
  }
};
}  // namespace

uint64_t launch_count() { return launches; }

void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) {
  const uint32_t threads = dims.x * dims.y * dims.z, warps = threads / 32u;
  B.cur = nullptr;
  B.idx = {0, 0, 0};
  if (threads == 0 || threads % 32u || dims.y != 1 || dims.z != 1) stop("blocks are whole warps in x");
  constexpr size_t kGuard = 4096;
  if (smem > 101376u) stop("more shared memory than a block of the device may have");
  if (smem + kGuard > B.sm_cap) stop("the test's shared region is too small");
  BlockOrder blocks(grid);
  while (fibers.size() < threads) fibers.emplace_back(new Fiber);
  B.grid = grid;
  B.dims = dims;
  B.sm_size = smem;
  kernel = std::move(body);
  std::vector<uint32_t> order(warps);
  for (uint32_t i = 0; i < warps; i++) order[i] = i;
  if (races_launch) races_launch();
  ++launches;  // All launch checks passed. A stop inside the grid still counts.
  uint3 pos{};
  for (pos.z = 0; pos.z < grid.z; pos.z++)
    for (pos.y = 0; pos.y < grid.y; pos.y++)
      for (pos.x = 0; pos.x < grid.x; pos.x++) {
        B.idx = blocks.index(grid, pos);
        scratch.clear();
        copy_snap_clear();
        memset(B.sm, 0xCD, smem);
        memset(B.sm + smem, 0x5A, kGuard);
        for (uint32_t t = 0; t < threads; t++) {
          Fiber* f = fibers[t].get();
          f->tid = {t, 0, 0};
          f->state = RUN;
          f->group = 0;
        }
        if (races_block) races_block();
        for (;;) {
          for (uint32_t i = warps; i > 1; i--) std::swap(order[i - 1], order[draw(i)]);
          for (uint32_t w : order) run_warp(w);
          uint32_t waiting = 0, done = 0;
          for (uint32_t t = 0; t < threads; t++) (fibers[t]->state == BLOCK ? waiting : done)++;
          if (waiting == 0) break;
          if (done != 0) stop("some threads left the kernel, others wait at a barrier");
          for (uint32_t t = 0; t < threads; t++) {
            B.cur = fibers[t].get();
            if (B.cur->barrier != fibers[0]->barrier) stop("threads of a block are at different barriers");
            B.cur->state = RUN;
          }
          if (!scratch.empty())
            for (auto& phase : phases) ++phase;
          B.cur = nullptr;
          if (races_block) races_block();
        }
        for (size_t i = 0; i < kGuard; i++)
          if (B.sm[smem + i] != 0x5A) stop("a write past the block's shared memory");
      }
  B.idx = pos;
}

}  // namespace emu

/* The scalar instructions by the names the kernels call them by, FP32 as its bits. */
extern "C" {
uint32_t emu_div(uint32_t a, uint32_t b) { return __float_as_uint(__fdiv_rn(__uint_as_float(a), __uint_as_float(b))); }
uint32_t emu_fma(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fmaf_rn(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_fmaf(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fmaf_rn(__uint_as_float(a), __uint_as_float(b), __uint_as_float(c))); }
uint32_t emu_mul_add(uint32_t a, uint32_t b, uint32_t c) { return __float_as_uint(__fadd_rn(__fmul_rn(__uint_as_float(a), __uint_as_float(b)), __uint_as_float(c))); }
int32_t emu_float2int(uint32_t v) { return __float2int_rn(__uint_as_float(v)); }
uint16_t emu_float2half(uint32_t v) { return emu::half_rn(__uint_as_float(v)); }
uint32_t emu_half2float(uint16_t h) { return __float_as_uint(emu::float_of_half(h)); }
}
