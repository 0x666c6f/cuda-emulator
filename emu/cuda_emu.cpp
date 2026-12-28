/* cuda_emu.cpp — the scheduler and scalar instruction exports. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

namespace emu {

thread_local Block B;

constexpr size_t kStack = 96u << 10;
constexpr uint32_t kMaxActiveBlocks = 64u;

struct StaticShared {
  uint8_t* base = nullptr;
  size_t bytes = 0;
};

struct VoteState {
  const void* site = nullptr;
  uint32_t arrived = 0;
  int pending = 0;
  int result = 0;
};

struct ScratchWord {
  uint32_t owner = UINT32_MAX;
  uint32_t readers = 0, writer = 0;
  uint64_t phase = 0;
};

struct SiteCount {
  const void* site = nullptr;
  uint64_t count = 0;
};

struct BlockSlot {
  uint64_t slot_id = 0;
  bool active = false;
  uint3 idx{};
  std::vector<std::unique_ptr<Fiber>> fibers;
  std::vector<uint8_t> sm_buf;
  std::vector<std::vector<uint8_t>> static_bufs;
  std::vector<ScratchWord> scratch;
  std::vector<uint64_t> phases;
  std::vector<VoteState> votes;
  std::vector<std::vector<SiteCount>> site_counts;
};

// Keep all simulator thread_local state in one object so shared_races can exclude it from PT_TLS tracking.
struct InternalTls {
  std::vector<BlockSlot> slots;
  BlockSlot* cur_slot = nullptr;
  std::function<void()> kernel;
  uint64_t launches = 0;
  uint32_t active_override = 0;
  std::vector<StaticShared> static_regions;
};
static thread_local InternalTls T;

static bool ranges_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
  return an && bn && a < b + bn && b < a + an;
}

bool is_internal_tls_byte(uintptr_t addr) {
  const uintptr_t b = reinterpret_cast<uintptr_t>(&B);
  const uintptr_t t = reinterpret_cast<uintptr_t>(&T);
  return (addr >= b && addr - b < sizeof(B)) || (addr >= t && addr - t < sizeof(T));
}

void shared_static(void* base, size_t bytes) {
  if (!base || !bytes) stop("shared_static: nonnull base and positive size required");
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  if (addr > UINTPTR_MAX - bytes) stop("shared_static: region overflows address space");
  if (B.sm_cap && ranges_overlap(addr, bytes, reinterpret_cast<uintptr_t>(B.sm), B.sm_cap))
    stop("shared_static: overlaps launch shared region");
  for (const StaticShared& r : T.static_regions)
    if (ranges_overlap(addr, bytes, reinterpret_cast<uintptr_t>(r.base), r.bytes))
      stop("shared_static: overlaps another static shared region");
  T.static_regions.push_back({static_cast<uint8_t*>(base), bytes});
}

void shared_static_clear() { T.static_regions.clear(); }

size_t static_shared_count() { return T.static_regions.size(); }

bool static_shared_at(size_t i, void** base, size_t* bytes) {
  if (i >= T.static_regions.size()) return false;
  *base = T.static_regions[i].base;
  *bytes = T.static_regions[i].bytes;
  return true;
}

static uint64_t bump_site_count(BlockSlot& slot, uint32_t tid, const void* site) {
  auto& vec = slot.site_counts[tid];
  for (SiteCount& sc : vec)
    if (sc.site == site) return ++sc.count;
  vec.push_back({site, 1});
  return 1;
}

static uint64_t get_site_count(const BlockSlot& slot, uint32_t tid, const void* site) {
  for (const SiteCount& sc : slot.site_counts[tid])
    if (sc.site == site) return sc.count;
  return 0;
}

void block_sync_arrive(const void* barrier, uint64_t round, uint32_t has_round) {
  if (!T.cur_slot || !B.cur) stop("__syncthreads outside a running block");
  B.cur->barrier = barrier;
  B.cur->barrier_round = round;
  B.cur->barrier_has_round = has_round;
  bump_site_count(*T.cur_slot, B.cur->tid.x, barrier);
}

static int block_sync_or_impl(const void* barrier, int predicate, uint64_t round, uint32_t has_round) {
  if (!T.cur_slot || !B.cur || B.cur->state != RUN) stop("__syncthreads_or outside a running block");
  auto& votes = T.cur_slot->votes;
  VoteState* v = nullptr;
  for (VoteState& s : votes)
    if (s.site == barrier) v = &s;
  if (!v) {
    votes.push_back({barrier, 0, 0, 0});
    v = &votes.back();
  }
  v->pending |= (predicate != 0);
  if (++v->arrived == B.dims.x) {
    v->result = v->pending;
    v->pending = 0;
    v->arrived = 0;
  }
  block_sync_arrive(barrier, round, has_round);
  yield(BLOCK);
  return v->result;
}

int block_sync_or(const void* barrier, int predicate) { return block_sync_or_impl(barrier, predicate, 0, 0); }

int block_sync_or_round(const void* barrier, int predicate, uint64_t round) {
  return block_sync_or_impl(barrier, predicate, round, 1);
}

static uint64_t parse_decimal(const char* text, uint64_t lo, uint64_t hi, const char* what) {
  if (!text || !text[0]) stop(what);
  uint64_t value = 0;
  for (const char* p = text; *p; ++p) {
    if (*p < '0' || *p > '9') stop(what);
    value = value * 10 + uint64_t(*p - '0');
    if (value > hi) stop(what);
  }
  if (value < lo) stop(what);
  return value;
}

void set_active_blocks(uint32_t count) {
  if (count > kMaxActiveBlocks) stop("invalid active block count");
  T.active_override = count;
}

static uint32_t resolve_active_blocks() {
  if (T.active_override != 0) return T.active_override;
  const char* env = getenv("CUDA_EMU_ACTIVE_BLOCKS");
  if (!env) return 1u;
  return static_cast<uint32_t>(parse_decimal(env, 1u, kMaxActiveBlocks, "invalid active block count"));
}

static uint64_t resolve_switch_rng() {
  const char* env = getenv("CUDA_EMU_BLOCK_SWITCH_SEED");
  if (!env) return (B.rng ^ 0xD6E8FEB86659FD93ull) | 1ull;
  const uint64_t seed = parse_decimal(env, 0u, UINT32_MAX, "invalid block switch seed");
  return (seed * 0x9E3779B97F4A7C15ull) | 1ull;
}

[[noreturn]] void stop(const char* what) {
  const Fiber* f = B.cur;
  fprintf(stderr, "cuda_emu: %s (block %u.%u.%u, thread %u, warp %u, lane %u)\n", what, B.idx.x, B.idx.y, B.idx.z,
          f ? f->tid.x : 0u, f ? f->tid.x / 32u : 0u, f ? f->tid.x % 32u : 0u);
  fflush(stderr);
  abort();
}

/* A fiber's stack is reused by the next block: it runs a body, says so, and waits for the next one. */
static void fiber_main() {
  for (;;) {
    T.kernel();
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
__attribute__((weak)) void races_slot(uint64_t slot, bool reset);
__attribute__((weak)) void races_interleaved(bool enabled);

static uint32_t draw_from(uint64_t& state, uint32_t n) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return static_cast<uint32_t>((state >> 32) % n);
}

static uint32_t draw(uint32_t n) { return draw_from(B.rng, n); }

/* Shadow only explicitly instrumented words. Ownership lasts one block. The publisher's
 * value survives a barrier, but earlier accesses can no longer conflict with later ones. */
void scratch_access(const void* address, size_t width, bool store) {
  if (!T.cur_slot || !B.cur || B.cur->state != RUN) stop("warp scratch outside a running lane");
  const uintptr_t offset = uintptr_t(address) - uintptr_t(B.sm);
  if ((width != 4 && (store || (width != 1 && width != 2))) || offset >= B.sm_size || width > B.sm_size - offset ||
      ((uintptr_t(address) | offset) & (width - 1)) != 0)
    stop("invalid warp scratch access");
  BlockSlot& slot = *T.cur_slot;
  if (slot.scratch.empty()) {
    slot.scratch.resize((B.sm_size + 3) / 4);
    slot.phases.assign(B.dims.x / 32, 1);
  }
  const uint32_t warp = B.cur->tid.x / 32, lane = 1u << (B.cur->tid.x % 32);
  ScratchWord& word = slot.scratch[offset / 4];
  if (word.owner == UINT32_MAX) {
    if (!store) stop("uninitialized warp scratch");
    word.owner = warp;
  }
  if (word.owner != warp) stop("warp scratch used by another warp");
  if (word.phase != slot.phases[warp]) {
    word.phase = slot.phases[warp];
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

static void execute_warp(BlockSlot& slot, uint32_t w) {
  Fiber* f[32];
  for (uint32_t i = 0; i < 32; i++) f[i] = slot.fibers[w * 32 + i].get();
  for (uint32_t i = 0; i < 32; i++) {
    B.cur = f[i];
    if (f[i]->state != WARP) stop("a warp instruction this lane does not take part in");
    if (f[i]->fn != f[0]->fn) stop("the lanes of a warp are at different instructions");
  }
  Lane* lanes[32];
  for (uint32_t i = 0; i < 32; i++) lanes[i] = &f[i]->lane;
  if (f[0]->fn == sync_warp) {
    for (uint32_t i = 1; i < 32; i++) {
      B.cur = f[i];
      if (memcmp(lanes[i]->in, lanes[0]->in, 8) != 0) stop("lanes of a warp are at different __syncwarp calls");
      if (lanes[i]->in[4] != lanes[0]->in[4] || memcmp(lanes[i]->in + 2, lanes[0]->in + 2, 8) != 0)
        stop("lanes of a warp are at different rounds of a __syncwarp");
    }
  }
  if (races_rows && f[0]->fn == ldmatrix_warp) races_rows(f);
  f[0]->fn(lanes);
  // Operand exchange (including MMA) is not a shared-memory fence.
  if (f[0]->fn == sync_warp && !slot.scratch.empty()) ++slot.phases[w];
  if (races_warp && f[0]->fn == sync_warp) races_warp(w);
  for (uint32_t i = 0; i < 32; i++) f[i]->state = RUN;
  B.cur = nullptr;
}

/* One warp until every lane is at a block barrier or done. */
static void run_warp(BlockSlot& slot, uint32_t w) {
  Fiber* f[32];
  for (uint32_t i = 0; i < 32; i++) f[i] = slot.fibers[w * 32 + i].get();
  for (;;) {
    const uint32_t first = draw(32), step = 2u * draw(16) + 1u;
    for (uint32_t i = 0; i < 32; i++) {
      Fiber* g = f[(first + i * step) & 31u];
      if (g->state == RUN) resume(g);
    }
    uint32_t at = 0;
    for (uint32_t i = 0; i < 32; i++) at += f[i]->state == WARP;
    if (at == 0) return;
    execute_warp(slot, w);
  }
}

static bool release_block_barrier(BlockSlot& slot, uint32_t threads) {
  uint32_t waiting = 0, done = 0;
  for (uint32_t t = 0; t < threads; t++) {
    const State s = slot.fibers[t]->state;
    if (s == BLOCK) ++waiting;
    else if (s == DONE) ++done;
    else return true;
  }
  if (waiting == 0) return false;
  if (done != 0) stop("some threads left the kernel, others wait at a barrier");
  const Fiber* ref = slot.fibers[0].get();
  const uint64_t ref_count = get_site_count(slot, 0, ref->barrier);
  for (uint32_t t = 0; t < threads; t++) {
    B.cur = slot.fibers[t].get();
    if (B.cur->barrier != ref->barrier) stop("threads of a block are at different barriers");
    if (B.cur->barrier_has_round != ref->barrier_has_round || B.cur->barrier_round != ref->barrier_round ||
        get_site_count(slot, t, ref->barrier) != ref_count)
      stop("threads of a block are at different rounds of a barrier");
    B.cur->state = RUN;
  }
  if (!slot.scratch.empty())
    for (auto& phase : slot.phases) ++phase;
  B.cur = nullptr;
  if (races_block) races_block();
  return true;
}

static void save_slot(BlockSlot& slot, size_t smem_total) {
  memcpy(slot.sm_buf.data(), B.sm, smem_total);
  for (size_t i = 0; i < T.static_regions.size(); ++i)
    memcpy(slot.static_bufs[i].data(), T.static_regions[i].base, T.static_regions[i].bytes);
}

static void load_slot(BlockSlot& slot, size_t smem_total) {
  T.cur_slot = &slot;
  B.idx = slot.idx;
  memcpy(B.sm, slot.sm_buf.data(), smem_total);
  for (size_t i = 0; i < T.static_regions.size(); ++i)
    memcpy(T.static_regions[i].base, slot.static_bufs[i].data(), T.static_regions[i].bytes);
  if (races_slot) races_slot(slot.slot_id, false);
}

static void init_slot(BlockSlot& slot, uint3 idx, uint32_t threads, size_t smem, size_t guard, bool buffered) {
  slot.active = true;
  slot.idx = idx;
  slot.scratch.clear();
  slot.votes.clear();
  while (slot.fibers.size() < threads) slot.fibers.emplace_back(new Fiber);
  slot.site_counts.assign(threads, {});
  for (uint32_t t = 0; t < threads; t++) {
    Fiber* f = slot.fibers[t].get();
    f->tid = {t, 0, 0};
    f->state = RUN;
    f->group = 0;
    f->copies.clear();
    f->barrier = nullptr;
    f->barrier_round = 0;
    f->barrier_has_round = 0;
  }
  T.cur_slot = &slot;
  B.idx = idx;
  if (buffered) {
    slot.sm_buf.resize(smem + guard);
    memset(slot.sm_buf.data(), 0xCD, smem);
    memset(slot.sm_buf.data() + smem, 0x5A, guard);
    slot.static_bufs.resize(T.static_regions.size());
    for (size_t i = 0; i < T.static_regions.size(); ++i) {
      slot.static_bufs[i].assign(T.static_regions[i].bytes, 0xCD);
    }
    load_slot(slot, smem + guard);
  } else {
    memset(B.sm, 0xCD, smem);
    memset(B.sm + smem, 0x5A, guard);
    if (races_slot) races_slot(slot.slot_id, false);
  }
  if (races_slot) races_slot(slot.slot_id, true);
  if (races_block) races_block();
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
  if (q < B.weights || q + bytes > B.weights + B.weight_bytes)
    stop("an __ldg of what is no weight: a kernel may have written it, and takes a plain load");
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

static bool advance_pos(dim3 grid, uint3& pos) {
  if (++pos.x < grid.x) return true;
  pos.x = 0;
  if (++pos.y < grid.y) return true;
  pos.y = 0;
  return ++pos.z < grid.z;
}
}  // namespace

uint64_t launch_count() { return T.launches; }

void run_grid(dim3 grid, dim3 dims, size_t smem, std::function<void()> body) {
  const uint32_t threads = dims.x * dims.y * dims.z, warps = threads / 32u;
  B.cur = nullptr;
  B.idx = {0, 0, 0};
  if (threads == 0 || threads % 32u || dims.y != 1 || dims.z != 1) stop("blocks are whole warps in x");
  constexpr size_t kGuard = 4096;
  if (smem > 101376u) stop("more shared memory than a block of the device may have");
  if (smem + kGuard > B.sm_cap) stop("the test's shared region is too small");
  BlockOrder blocks(grid);
  const uint32_t active_cap = resolve_active_blocks();
  uint64_t switch_rng = active_cap > 1 ? resolve_switch_rng() : 0;
  if (T.slots.size() < active_cap) {
    const size_t old = T.slots.size();
    T.slots.resize(active_cap);
    for (size_t i = old; i < active_cap; ++i) T.slots[i].slot_id = i;
  }
  B.grid = grid;
  B.dims = dims;
  B.sm_size = smem;
  T.kernel = std::move(body);
  if (races_interleaved) races_interleaved(active_cap > 1);
  if (races_launch) races_launch();
  ++T.launches;  // All launch checks passed. A stop inside the grid still counts.
  const bool empty_grid = (grid.x == 0 || grid.y == 0 || grid.z == 0);
  if (empty_grid) {
    T.cur_slot = nullptr;
    B.idx = {0, 0, 0};
    return;
  }

  if (active_cap == 1) {
    std::vector<uint32_t> order(warps);
    for (uint32_t i = 0; i < warps; i++) order[i] = i;
    BlockSlot& slot = T.slots[0];
    uint3 pos{};
    do {
      init_slot(slot, blocks.index(grid, pos), threads, smem, kGuard, false);
      for (;;) {
        for (uint32_t i = warps; i > 1; i--) std::swap(order[i - 1], order[draw(i)]);
        for (uint32_t w : order) run_warp(slot, w);
        if (!release_block_barrier(slot, threads)) break;
      }
      for (size_t i = 0; i < kGuard; i++)
        if (B.sm[smem + i] != 0x5A) stop("a write past the block's shared memory");
    } while (advance_pos(grid, pos));
    T.cur_slot = nullptr;
    B.idx = {0, 0, grid.z};
    return;
  }

  // Interleaved multi-block scheduler (ABI 3): up to active_cap blocks share the host thread in turns.
  const size_t smem_total = smem + kGuard;
  std::vector<size_t> active;
  uint3 next_pos{};
  bool has_more = true;
  while (has_more && active.size() < active_cap) {
    const size_t sid = active.size();
    init_slot(T.slots[sid], blocks.index(grid, next_pos), threads, smem, kGuard, true);
    save_slot(T.slots[sid], smem_total);
    active.push_back(sid);
    has_more = advance_pos(grid, next_pos);
  }
  std::vector<uint32_t> ready_warps;
  std::vector<uint32_t> ready_lanes;
  while (!active.empty()) {
    const size_t pos_in_active = draw_from(switch_rng, static_cast<uint32_t>(active.size()));
    const size_t sid = active[pos_in_active];
    BlockSlot& slot = T.slots[sid];
    load_slot(slot, smem_total);
    ready_warps.clear();
    for (uint32_t w = 0; w < warps; ++w) {
      bool any_run = false, any_warp = false;
      for (uint32_t i = 0; i < 32; ++i) {
        const State st = slot.fibers[w * 32 + i]->state;
        any_run |= st == RUN;
        any_warp |= st == WARP;
      }
      if (any_run || any_warp) ready_warps.push_back(w);
    }
    if (!ready_warps.empty()) {
      const uint32_t w = ready_warps[draw(static_cast<uint32_t>(ready_warps.size()))];
      ready_lanes.clear();
      uint32_t at_warp = 0;
      for (uint32_t i = 0; i < 32; ++i) {
        const State st = slot.fibers[w * 32 + i]->state;
        if (st == RUN) ready_lanes.push_back(w * 32 + i);
        else if (st == WARP) ++at_warp;
      }
      if (!ready_lanes.empty()) {
        Fiber* g = slot.fibers[ready_lanes[draw(static_cast<uint32_t>(ready_lanes.size()))]].get();
        resume(g);
        uint32_t run_left = 0, warp_now = 0;
        for (uint32_t i = 0; i < 32; ++i) {
          const State st = slot.fibers[w * 32 + i]->state;
          run_left += st == RUN;
          warp_now += st == WARP;
        }
        if (run_left == 0 && warp_now > 0) execute_warp(slot, w);
      } else if (at_warp > 0) {
        execute_warp(slot, w);
      }
    }
    if (!release_block_barrier(slot, threads)) {
      for (size_t i = 0; i < kGuard; i++)
        if (B.sm[smem + i] != 0x5A) stop("a write past the block's shared memory");
      slot.active = false;
      if (has_more) {
        init_slot(slot, blocks.index(grid, next_pos), threads, smem, kGuard, true);
        save_slot(slot, smem_total);
        has_more = advance_pos(grid, next_pos);
      } else {
        active.erase(active.begin() + static_cast<ptrdiff_t>(pos_in_active));
      }
    } else {
      save_slot(slot, smem_total);
    }
  }
  T.cur_slot = nullptr;
  B.idx = {0, 0, grid.z};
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
