// SPDX-License-Identifier: Apache-2.0
// Private child of running.py. Only use a fresh build after its source check.
// One process per refusal. Audit synchronously at abort, outside signal handlers.
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <new>
#include <string>

#include "api.h"
#include "mma_exact.h"

namespace {
using U = uint32_t;
using Half = void (*)(float*, const U*, const U*);
using BFloat = void (*)(float*, const U*, U, U);
namespace exact = emu::mma_exact;
static_assert(CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);
static_assert(std::is_same_v<decltype(&exact::fp16), Half>);
static_assert(std::is_same_v<decltype(&exact::mma_bf16), BFloat>);
static_assert(std::is_same_v<decltype(&exact::mma_bf16_acc), BFloat>);
static_assert(sizeof(float) == 4 && alignof(float) >= alignof(U));
Half volatile half = exact::fp16;
BFloat volatile zero = exact::mma_bf16, acc = exact::mma_bf16_acc;

enum Op { FP, Zero, Acc };
alignas(128) unsigned char shared[4096];
constexpr U poison = 0x7fc12345;
U word(float f) {
  U u;
  memcpy(&u, &f, 4);
  return u;
}
void invoke(Op op, float* c, const U* a, const U* b) {
  if (op == FP) return half(c, a, b);
  (op == Zero ? zero : acc)(c, a, b[0], b[1]);
}

// All expected words below are literals or exactly representable small integers.
U compared, unlike;
void compare(const float c[4], U expected) {
  for (int j = 0; j < 4; ++j) {
    unlike += word(c[j]) != expected;
    ++compared;
  }
}
void tags(Op op, U launch, U t) {
  // A single outer product, with launch-dependent scale and warp-dependent sign.
  static constexpr U fp[] = {0x3c00,0x4000,0x4200,0x4400,0x4500,0x4600,0x4700,0x4800,
                             0x4880,0x4900,0x4980,0x4a00,0x4a80,0x4b00,0x4b80,0x4c00};
  static constexpr U bf[] = {0x3f80,0x4000,0x4040,0x4080,0x40a0,0x40c0,0x40e0,0x4100,
                             0x4110,0x4120,0x4130,0x4140,0x4150,0x4160,0x4170,0x4180};
  const U g = t % 32 / 4, s = t % 4;
  const U* table = op == FP ? fp : bf;
  const U shift = launch * (op == FP ? 1024u : 128u);
  const U a[4] = {s ? 0u : table[g] + shift, s ? 0u : table[g+8] + shift, 0, 0};
  const U b[2] = {s ? 0u : table[g] | (t >= 32 ? 0x8000u : 0u), 0};
  float c[4];
  U want[4];
  for (int r = 0; r < 4; ++r) {
    const int row = int(g) + 8*(r/2), col = 2*int(s) + r%2;
    const int bias = 256 + 8*row + col;
    if (op == Zero) memcpy(c+r, &poison, 4);
    else c[r] = float(bias);
    const int product = (row+1)*(col+1)*(int(launch)+1)*(t >= 32 ? -1 : 1);
    want[r] = word(float(product + (op == Zero ? 0 : bias)));
  }
  invoke(op, c, a, b);
  for (int r = 0; r < 4; ++r) {
    unlike += word(c[r]) != want[r];
    ++compared;
  }
}

struct Sample {
  U x, y, z, w, last, factor;  // A,B at k=0,1,15
  U c, expected;
};

void boundaries(Op op, U s) {
  const bool fp = op == FP, ignore = op == Zero;
  const U one = fp ? 0x3c00 : 0x3f80, huge = fp ? 0x7800 : 0x7f7f;
  const U small = fp ? 1 : 0x3700;
  const Sample cases[] = {
      // The first and last products cancel even when each exceeds FP32 range.
      {huge, huge, 0x8001, small, huge|0x8000, huge, 0, fp ? 0xa7800000u : 0x80000000u},
      {huge, huge, 0x8001, small+1, huge|0x8000, huge, 0, fp ? 0xa8000000u : 0x80000001u},
      {huge, huge, 0, 0, huge|0x8000, huge, 0x80000000, 0},
      {huge, huge, 0, 0, huge|0x8000, huge, 0x80000001, ignore ? 0u : 0x80000001u},
      // Even and odd ties after adding one or three units of 2^-24.
      {one, one, fp ? 1u : 0x3380u, one, 0, 0, 0, 0x3f800000},
      {one, one, fp ? 3u : 0x3440u, one, 0, 0, 0, 0x3f800002},
      {one|0x8000, one, 0, 0, 0, 0, 0x3f800000, ignore ? 0xbf800000u : 0u},
      {huge|0x8000, huge, 0, 0, 0, 0, 0, fp ? 0xce800000u : 0xff800000u},
      {fp ? 0x400u : 0x80u, fp ? 0x400u : one, 0, 0, 0, 0,
       fp ? 0xb1800000u : 0x80000001u, fp ? 0u : (ignore ? 0x00800000u : 0x007fffffu)},
  };
  for (const Sample& v : cases) {
    const U first = s == 0 ? v.x | (v.z << 16) : 0;
    const U last = s == 3 ? v.last << 16 : 0;
    const U a[4] = {first, first, last, last};
    const U b[2] = {s == 0 ? v.y | (v.w << 16) : 0, s == 3 ? v.factor << 16 : 0};
    float c[4];
    for (float& x : c) memcpy(&x, &v.c, 4);
    invoke(op, c, a, b);
    compare(c, v.expected);
  }
}

void aliases(Op op) {
  // C backs A's byte copy. 0x4000 is 2 in either format. Eight products
  // of 2*2 and, only in slots 0 and 1 of accumulating forms, C=2+2^-8.
  constexpr U pair = 0x40004000;
  const U data[4] = {pair, pair, 0, 0};
  float c[4];
  memcpy(c, data, sizeof c);
  invoke(op, c, reinterpret_cast<const U*>(c), data);
  for (int j = 0; j < 4; ++j) {
    unlike += word(c[j]) != (op != Zero && j < 2 ? 0x42080400u : 0x42000000u);
    ++compared;
  }
  if (op == FP) {
    for (float& x : c) x = -32;
    half(c, data, data);  // the two packed input arrays share their first two words
    compare(c, 0);
  }
}
int legal() {
  for (U launch = 0; launch < 2; ++launch) {
    emu::run_grid(1, 64, 0, [launch] {
      const U t = emu::B.cur->tid.x;
      for (Op op : {FP, Zero, Acc}) {
        tags(op, launch, t);
        boundaries(op, t%4);
        aliases(op);
      }
    });
  }
  fprintf(stderr, "%u words, %u unlike\n", compared, unlike);
  return unlike || compared != 17408 || emu::launch_count() != 2 || emu::B.cur;
}

// Refusals. Each operand has its own initialized, naturally aligned mapping.
// The protected cases pass pointers, never a caller-side dereference of an
// inaccessible page. BF16 B0/B1 are values and have already been evaluated.
template <class T, int N>
struct Page {
  struct Words { T v[N]; };
  Words* p = nullptr;
  unsigned char saved[sizeof(Words)];
  bool hidden = false;
  void prepare(int protection) {
    long n = sysconf(_SC_PAGESIZE);
    if (n < long(sizeof(Words))) _exit(80);
    void* mem = mmap(nullptr, size_t(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) _exit(81);
    p = new (mem) Words{};
    memset(p, 0x39, sizeof *p);
    memcpy(saved, p, sizeof saved);
    hidden = protection == PROT_NONE;
    if (mprotect(mem, size_t(n), protection)) _exit(82);
  }
  bool changed() const { return !hidden && memcmp(saved, p, sizeof saved) != 0; }
};
Page<float, 4> cpage;
Page<U, 4> apage;
Page<U, 2> bpage;

struct Snapshot {
  unsigned char block[sizeof(emu::Block)];
  uint64_t launches;
  emu::Fiber* f;
  unsigned char at[sizeof(jmp_buf)];
  emu::State state;
  emu::WarpFn fn;
  U tid, group;
  const void* barrier;
  size_t copies;
  emu::Lane own, warp[32];
  emu::Lane* peers[32];
  bool ready;

  void take(emu::Lane* const* lanes) {
    memcpy(block, &emu::B, sizeof block);
    launches = emu::launch_count();
    f = emu::B.cur;
    if (f) {
      memcpy(at, &f->at, sizeof at);
      state = f->state;
      fn = f->fn;
      tid = f->tid.x;
      group = f->group;
      barrier = f->barrier;
      copies = f->copies.size();
      own = f->lane;
    }
    if (lanes) {
      for (U i = 0; i < 32; ++i) {
        peers[i] = lanes[i];
        warp[i] = *lanes[i];
      }
    }
    ready = true;
  }
  bool changed() const {
    if (emu::B.cur != f || memcmp(block, &emu::B, sizeof block) || launches != emu::launch_count()) return true;
    if (f && (memcmp(at, &f->at, sizeof at) || state != f->state || fn != f->fn || tid != f->tid.x ||
              group != f->group || barrier != f->barrier || copies != f->copies.size() ||
              memcmp(&own, &f->lane, sizeof own))) return true;
    if (peers[0])
      for (U i = 0; i < 32; ++i)
        if (memcmp(&warp[i], peers[i], sizeof warp[i])) return true;
    return false;
  }
} snapshot{};

Op chosen;
std::string where, page;
void outside(emu::Lane* const* lanes = nullptr) {
  const bool host = where == "before" || where == "after";
  if (host ? emu::B.cur != nullptr : (!emu::B.cur || emu::B.cur->state != emu::WARP)) _exit(83);
  if (emu::launch_count() != (where == "before" ? 0u : 1u)) _exit(84);
  snapshot.take(lanes);
  if (where == "audit") {
    if (page == "operand") apage.saved[0] ^= 1;
    else if (page == "context") snapshot.warp[17].in[9] ^= 1;
    else _exit(85);
    emu::stop("audit control");
  }
  // With valid storage and no guard, warp_op itself would stop too late.
  // Its diagnostic cannot match the required public-entry diagnostic.
  if (chosen == FP) half(cpage.p->v, apage.p->v, bpage.p->v);
  else (chosen == Zero ? zero : acc)(cpage.p->v, apage.p->v, 0x7f807f80u, 0x7fc17fc1u);
  _exit(86);
}
void exchange(emu::Lane* const lanes[32]) { outside(lanes); }
void warm(emu::Lane* const lanes[32]) {
  for (U i = 0; i < 32; ++i)
    for (U j = 0; j < 4; ++j) lanes[i]->out[j] = 1+4*i+j;
}
void suspend() {
  const U t = emu::B.cur->tid.x;
  U in[16];
  for (U i = 0; i < 16; ++i) in[i] = 100+16*t+i;
  emu::warp_op(warm, in, 16);
  if (where == "after" || (where == "second" && t < 32)) return;
  static const int site = 0;
  if (where == "barrier") emu::block_sync(&site);
  emu::warp_op(exchange, in, 16);
}
void refusal() {
  const auto access = [](const char* name) {
    if (page == name) return PROT_NONE;
    return page == "ro" ? PROT_READ : PROT_READ | PROT_WRITE;
  };
  cpage.prepare(access("c"));
  apage.prepare(access("a"));
  bpage.prepare(access("b"));
  if (where == "before") outside();
  emu::run_grid(1, where == "after" || where == "second" ? 64 : 32, 0, suspend);
  if (where == "after") outside();
}

// Running lanes reach the old operand and instruction-identity checks.
void bad_lane() {
  U a[4] = {}, b[2] = {};
  float c[4] = {};
  Op op = chosen;
  if (emu::B.cur->tid.x == 5) {
    const U inf = op == FP ? 0x7c00 : 0x7f80;
    if (where == "mix") op = op == FP ? Zero : (op == Zero ? Acc : FP);
    else if (page == "a") a[3] = inf << 16;
    else if (page == "b") b[1] = inf << 16;
    else if (page == "c") memcpy(c+3, &poison, 4);
  }
  invoke(op, c, a, b);
}
}  // namespace

extern "C" [[noreturn]] void __real_abort();
extern "C" [[noreturn]] void __wrap_abort() {
  if (snapshot.ready) {
    const bool operands = apage.changed() || bpage.changed() || cpage.changed();
    const bool context = snapshot.changed();
    fprintf(stderr, "operands=%d context=%d\n", int(operands), int(context));
    fflush(stderr);
  }
  __real_abort();
}

int main(int argc, char** argv) {
  if (argc != 4 || prctl(PR_SET_DUMPABLE, 0) || prctl(PR_SET_PDEATHSIG, SIGKILL)) return 2;
  signal(SIGABRT, SIG_DFL);
  signal(SIGSEGV, SIG_DFL);
  alarm(6);
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  const std::string op = argv[1];
  where = argv[2];
  page = argv[3];
  if (op == "all" && where == "legal") return legal();
  if (op == "fp16") chosen = FP;
  else if (op == "bf_zero") chosen = Zero;
  else if (op == "bf_acc") chosen = Acc;
  else return 2;
  if (where == "mix" || where == "nonfinite") emu::run_grid(1, 32, 0, bad_lane);
  else if (where == "before" || where == "after" || where == "exchange" ||
           where == "second" || where == "barrier" || where == "audit") refusal();
  return 3;
}
