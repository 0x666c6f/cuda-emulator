// SPDX-License-Identifier: Apache-2.0
// Sparkplug's unchanged k11_dsa.cu, which holds K12, on the CPU: cases on stdin, what each one left in memory on stdout. It
// computes and judges nothing: check.py has the inputs, the expected results and the format.
#define SPARKPLUG_EMU_MAKE_UINT4
#define SPARKPLUG_EMU_ATOMIC_ADD_U32  // K11's: it has to compile, and does not run
#define SPARKPLUG_EMU_ENABLE_CLZ      // likewise
#include "cuda_emu.h"
#include "fsub_rn.h"
#include "mma_exact.h"
#include "tensor_inputs.h"
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define __align__(n) __attribute__((aligned(n)))

namespace {

// ---- the PTX of K12, each by its text and its operands

constexpr bool same(const char* a, const char* b) {
  while (*a && *a == *b) a++, b++;
  return *a == *b;
}
template <bool KNOWN>
void ptx() { static_assert(KNOWN, "PTX that this wrapper does not know"); }

struct { const uint8_t* at; size_t size; } kv_rows[2];  // the live allocations that KV rows may be loaded from

uint4 gather(const void* p, uint64_t) {
  for (const auto& kv : kv_rows)
    if (kv.at && (uintptr_t)p - (uintptr_t)kv.at < kv.size) return emu::tensor_inputs::gather16(kv.at, kv.size, p);
  return emu::tensor_inputs::gather16(kv_rows[0].at, kv_rows[0].size, p);  // stops: outside
}
template <int MODE>
uint64_t no_policy() { return 0; }  // which lines L2 evicts first: nothing here has an L2

// ---- launches: K12's three kernels and no other

struct Launch { uint32_t kernel, x, y; };
std::vector<Launch> launches;
void* shared_of(const char* kernel);

template <class... K, class... A>
void launch(const char* name, void (*kernel)(K...), dim3 grid, uint32_t block, size_t smem, A&&... args) {
  static const char* const known[] = {"k_smqa_tc", "k_smqa", "k_smqa_merge"};
  uint32_t i = 0;
  while (i < 3 && !same(name, known[i])) i++;
  if (i == 3) emu::stop("a launch of a kernel that is not K12's");
  launches.push_back({i, grid.x, grid.y});
  emu::shared_region(shared_of(name), 101376 + 4096);
  emu::run_grid(grid, block, smem, [&] { kernel(args...); });
}

// The kernels' extern __shared__ arrays: a block's limit and the emulator's guard.
alignas(128) thread_local uint32_t smw[(101376 + 4096) / 4];
alignas(128) thread_local float sm[(101376 + 4096) / 4];
thread_local uint32_t xs[1], keysm[1];  // K11's
alignas(8) thread_local uint32_t selsm[1];
void* shared_of(const char* kernel) { return same(kernel, "k_smqa_merge") ? (void*)sm : (void*)smw; }

}  // namespace

#undef spk_launch
#define spk_launch(rt, kernel, ...) launch(#kernel, kernel, __VA_ARGS__)
#define spk_ld_gather16 gather
#define spk_l2_policy no_policy

// The file has four asm statements. One of another line does not compile, and neither does one of another text.
#undef asm
#undef volatile
#define PTX_AT(line) PTX_##line
#define PTX_ON(line) PTX_AT(line)
#define asm(...) PTX_ON(__LINE__)(#__VA_ARGS__)
#define PTX_442(text) emu::no_instruction()  // K11's scan
#define PTX_1383(text)                                                                                       \
  (ptx<same(text, "\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(h) : \"h\"((uint16_t)codes)")>(),                \
   h = emu::tensor_inputs::e4m3x2_to_f16x2(codes))
#define PTX_1386(text)                                                                                       \
  (ptx<same(text, "\"cvt.rn.bf16x2.f32 %0, %1, %2;\" : \"=r\"(r) : \"f\"(hi), \"f\"(lo)")>(),                \
   r = emu::pack_bfloat_pair(lo, hi))
#define volatile(...)                                                                                        \
  ("" : : "r"((ptx<same(#__VA_ARGS__,                                                                        \
    "\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "          \
    "{%0,%1,%2,%3};\\n\" : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3]) : \"r\"(a[0]), "           \
    "\"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1)")>(),                                       \
    emu::mma_exact::mma_bf16_acc(c, a, b0, b1), 0)))
#include "k11_dsa.cu"
#undef asm
#undef volatile

namespace {

const size_t kGuard = 64;

void get(void* to, size_t n) {
  if (fread(to, 1, n, stdin) != n) { fputs("the input ends early\n", stderr); exit(3); }
}
template <class T = uint32_t>
T word() { T v; get(&v, sizeof v); return v; }
void put(const void* from, size_t n) { fwrite(from, 1, n, stdout); }
void put(uint32_t v) { put(&v, 4); }

// Bytes between two guards, `skew` bytes off a 64-byte boundary.
struct Buffer {
  std::vector<uint8_t> all, before;
  uint8_t* at;
  size_t size;
  Buffer(const void* from, size_t n, size_t skew = 0) : all(n + 3 * kGuard + skew, 0xA5), size(n) {
    at = all.data() + kGuard;
    at += (64 - (uintptr_t)at % 64) % 64 + skew;
    if (n) memcpy(at, from, n);
    before = all;
  }
  Buffer(Buffer&&) = default;
  bool guarded() const {  // everything but the bytes themselves
    const size_t lo = at - all.data();
    return !memcmp(all.data(), before.data(), lo) && !memcmp(at + size, before.data() + lo + size, all.size() - lo - size);
  }
  bool same() const { return all == before; }
};

Buffer read(size_t skew = 0) {
  std::vector<uint8_t> v(word());
  get(v.data(), v.size());
  return Buffer(v.data(), v.size(), skew);
}
void write(const Buffer& b) { put((uint32_t)b.size); put(b.at, b.size); }

// A slot's KV rows at their real distances: address space for all of them, and memory only for the pages that hold a row
// of the case. Those can be read, the rest cannot be touched at all, nor can what follows the last row. Around the rows
// every byte is 0x7F, an E4M3 NaN.
struct KvRows {
  uint8_t* base;
  size_t mapped;
  KvRows(size_t size, uint32_t skew, uint32_t width, uint32_t rows) : mapped((size + skew + 0x1FFFFu) & ~(size_t)0xFFFFu) {
    base = (uint8_t*)mmap(nullptr, mapped, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) { fputs("no address space for the KV rows\n", stderr); exit(3); }
    const size_t page = sysconf(_SC_PAGESIZE);
    std::vector<uint8_t> row(width);
    std::vector<std::pair<uint8_t*, size_t>> held;
    std::vector<bool> open(mapped / page);
    for (uint32_t i = 0; i < rows; i++) {
      const size_t at = (size_t)word() * width + skew;
      get(row.data(), width);
      if (at + width > mapped) { fputs("a KV row outside its array\n", stderr); exit(3); }
      const size_t lo = at / page, n = (at + width - 1) / page - lo + 1;
      mprotect(base + lo * page, n * page, PROT_READ | PROT_WRITE);
      for (size_t k = lo; k < lo + n; k++) {
        if (!open[k]) memset(base + k * page, 0x7F, page);
        open[k] = true;
      }
      memcpy(base + at, row.data(), width);
      held.push_back({base + lo * page, n * page});
    }
    for (auto [p, n] : held) mprotect(p, n, PROT_READ);
  }
  KvRows(KvRows&& o) : base(o.base), mapped(o.mapped) { o.base = nullptr; }
  ~KvRows() { if (base) munmap(base, mapped); }
};

void on_fault(int, siginfo_t* info, void*) {
  const char *in = "a load or a store of KV memory that holds no row of the case\n", *out = "a crash\n", *say = out;
  for (const auto& kv : kv_rows)
    if (kv.at && (uintptr_t)info->si_addr - (uintptr_t)kv.at < kv.size) say = in;
  if (::write(2, say, strlen(say))) {}
  _exit(9);
}

enum { QKV, SEL, OUT, PARTS, BUFFERS, CTL = BUFFERS, SLOT };

void one() {
  const uint32_t k11 = word();
  SpkSmqaArgs a = {};
  a.rows = word(); a.kv_layer = word(); a.heads = word(); a.head_dim = word(); a.topk = word(); a.row_sel = word();
  a.parts_floats = word(); a.entry_rows = word();
  const uint32_t commit_row = word(), seed = word(), null = word(), skewed = word(), skew = word(), layer = word(), width = word();
  const uint32_t entries = word();
  std::vector<Buffer> b, tables;
  for (uint32_t i = 0; i < BUFFERS; i++) b.push_back(read(i == skewed ? skew : 0));
  std::vector<KvRows> kv;
  std::vector<SpkSlotView> slots(entries);
  kv_rows[0] = kv_rows[1] = {};
  for (uint32_t e = 0; e < entries; e++) {
    memset(&slots[e], 0x5A, sizeof slots[e]);
    slots[e].capacity_tokens = word<uint64_t>();
    tables.push_back(read());
    slots[e].page_table = tables[e].size ? (const uint32_t*)tables[e].at : nullptr;
    const uint64_t size = word<uint64_t>();
    const uint32_t off = word(), rows = word();
    kv.emplace_back(size, off, width, rows);
    slots[e].kv_rows[layer] = kv[e].base + off;
    kv_rows[e] = {kv[e].base, kv[e].mapped};
  }
  SpkStepCtl c;
  memset(&c, 0x5A, sizeof c);
  c.commit_row = commit_row;
  Buffer ctl(&c, sizeof c), slot(slots.data(), entries * sizeof(SpkSlotView));
  auto at = [&](uint32_t i, const Buffer& x) -> uint8_t* { return i == null ? nullptr : x.at; };
  a.qkv = at(QKV, b[QKV]); a.sel = at(SEL, b[SEL]); a.out = at(OUT, b[OUT]);
  a.parts = b[PARTS].size ? at(PARTS, b[PARTS]) : nullptr;
  a.ctl = (SpkStepCtl*)at(CTL, ctl); a.slot = (SpkSlotView*)at(SLOT, slot);

  static SpkRt* rt = emu::runtime(20);
  rt->err[0] = 0;
  emu::B.rng = seed;
  launches.clear();
  SpkStatus status;
  if (k11) {  // the other entry point of the file, far enough to launch
    SpkDsaIndexArgs x = {};
    x.qkv = x.x = a.qkv; x.sel = b[OUT].at; x.ctl = a.ctl; x.slot = a.slot; x.ops = SPK_DSA_EXTEND; x.rows = 1;
    x.topk = 1; x.from_ctl = 1; x.head_dim = a.head_dim; x.q_heads = a.heads; x.idx_dim = 32; x.idx_heads = 1; x.window = 1;
    status = spk_k_dsa_index(rt, &x);
  } else {
    status = spk_k_smqa_attend(rt, &a);
  }

  bool kept = slot.same() && ctl.same() && b[QKV].same() && b[SEL].same() && b[OUT].guarded() && b[PARTS].guarded();
  for (const Buffer& t : tables) kept = kept && t.same();
  put((uint32_t)status); put(kept);
  const std::string said = rt->err;
  put((uint32_t)said.size()); put(said.data(), said.size());
  put((uint32_t)launches.size());
  for (const Launch& l : launches) { put(l.kernel); put(l.x); put(l.y); }
  write(b[OUT]); write(b[PARTS]);
}

}  // namespace

int main() {
  static uint8_t stack[1 << 16];  // a fault can come on a fiber's own small stack
  stack_t other = {};
  other.ss_sp = stack;
  other.ss_size = sizeof stack;
  sigaltstack(&other, nullptr);
  struct sigaction act = {};
  act.sa_sigaction = on_fault;
  act.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigaction(SIGSEGV, &act, nullptr);
  sigaction(SIGBUS, &act, nullptr);
  for (uint32_t n = word(); n > 0; n--) one();
  return 0;
}
