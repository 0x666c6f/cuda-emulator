// SPDX-License-Identifier: Apache-2.0
// Isolated counter-side interpreter for compiler output of pinned test inputs.
// No device or driver calls. Arithmetic and synchronization use emulator helpers.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda_emu.h"
#include "ptx_inline.h"
#include "grid.h"

#if !defined(CUDA_EMULATOR_PTX_TRACE) || !CUDA_EMULATOR_PTX_TRACE
#error "counter-side PTX replay requires CUDA_EMULATOR_PTX_TRACE=1"
#endif

namespace emu::ptx_trace {

using Word = uint64_t;
using U = uint32_t;
using Byte = uint8_t;
using std::vector;
enum class Act {
  Add,
  Add64,
  AddF,
  And16,
  And32,
  And64,
  Any,
  AsyncCommit,
  AsyncCopy,
  Ballot,
  Bfly,
  BlockSync,
  Clz,
  Div,
  Div64,
  EqS16,
  EqS32,
  EqS64,
  FmaF,
  Fp4,
  Fp8,
  GeU32,
  GeU64,
  GlobalRead1,
  GlobalRead2,
  GlobalRead4,
  GlobalRead8,
  GlobalWrite4,
  GridDependency,
  GtS32,
  GtU32,
  GtU64,
  Half,
  High16,
  Idx,
  If,
  Jump,
  LeU32,
  LeU64,
  Left,
  LocalRead4,
  LocalWrite4,
  LtS32,
  LtU32,
  LtU64,
  Mad,
  Mad64,
  Max,
  Max64,
  MaxF,
  Min,
  Min64,
  Mov32,
  Mov64,
  Mul,
  Mul64,
  MulF,
  MulWide,
  Narrow16,
  Narrow8,
  NeS16,
  NeS32,
  NeS64,
  Neg,
  Not,
  NotP,
  Or32,
  Or64,
  Pack,
  ParamRead4,
  ParamRead8,
  Policy,
  Pop,
  ReduceMin,
  Rem,
  Return,
  Right,
  SAdd,
  SMin,
  Select,
  Select64,
  SharedRead4,
  SharedWrite4,
  Shl,
  Shl64,
  Shr,
  Shr64,
  Sub,
  Sub64,
  Unpack,
  Up,
  Wait0,
  Wait1,
  WarpSync,
  Xor32
};
struct Op {
  Act act;
  Site site;
  std::array<unsigned, 5> operand;
  int bias;
  unsigned size, outputs;
};
struct Kernel {
  unsigned slots, scratch, local, bytes, maxntid;
  bool dynamic;
  vector<std::pair<unsigned, unsigned>> params;
  vector<std::pair<unsigned, Word>> constants;
  vector<Op> op;
  const char* digest;
};
struct Region {
  Word base, size;
  std::string name;
  bool write;
};
struct Buffers {
  vector<Region> spans;

  void add(const std::string& name, const void* base, size_t n, bool write = false) {
    check_name(name);
    if (!base || !n || uintptr_t(base) % 32 || n > (Word(1) << 32) || Word(base) + n < Word(base))
      throw std::invalid_argument("invalid allocation range");
    for (auto& s : spans)
      if (s.name == name || (s.base < Word(base) + n && s.base + s.size > Word(base)))
        throw std::invalid_argument("ambiguous allocation");
    spans.push_back({Word(base), n, name, write});
  }
  std::vector<Allocation> buffers() const {
    std::vector<Allocation> result;
    for (const auto& r : spans) result.push_back({r.name, reinterpret_cast<const void*>(r.base), r.size});
    return result;
  }
  unsigned locate(Word addr, unsigned n, bool writing = false) const {
    for (unsigned j = 0; j < spans.size(); ++j) {
      auto& r = spans[j];
      if (n <= r.size && addr - r.base <= r.size - n) {
        if (writing && !r.write) emu::stop("attempted write to input");
        return j;
      }
    }
    emu::stop("unregistered global address");
  }
};

struct Arguments {
  const Kernel& program;
  vector<Byte> packed;
  size_t used = 0;
  explicit Arguments(const Kernel& k) : program(k), packed(k.bytes) {}
  template <class T>
  void add(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    auto [base, size] = program.params.at(used);
    ++used;
    if (size != sizeof(T) || size + base > packed.size()) emu::stop("parameter mismatch");
    if constexpr (std::is_null_pointer_v<T>)
      std::memset(packed.data() + base, 0, size);
    else
      std::memcpy(packed.data() + base, &value, size);
  }
};

inline Word fetch(const Byte* src, unsigned bytes) {
  Word v = 0;
  std::memcpy(&v, src, bytes);
  return v;
}
inline void put(Byte* dst, Word value, unsigned bytes) { std::memcpy(dst, &value, bytes); }
inline float f(Word x) { return emu::bits<float>(U(x)); }
inline U u(float x) { return emu::bits<U>(x); }
inline Byte* checked(Byte* base, size_t count, Word offset, unsigned n) {
  if (n > count || offset > count - n || offset % n) emu::stop("memory range or alignment");
  return base + offset;
}

inline void execute(Thread& t, const Arguments& args, const Buffers& memory) {
  const auto& k = args.program;
  vector<Word> reg(k.slots);
  vector<Byte> defined(k.slots);
  // All non-register operands and hardware indices have dependency tag
  // zero. A missing definition on a taken path must not read as zero.
  defined[0] = 1;
  vector<Byte> local(k.local, 0xa5);
  for (auto [i, v] : k.constants) reg[i] = v;
  reg[1] = emu::B.cur->tid.x;
  reg[2] = emu::B.dims.x;
  reg[3] = emu::B.idx.x;
  reg[4] = emu::B.grid.x;
  const auto* code = k.op.data();
  unsigned pc = 0;
  for (unsigned steps = 0; steps < 20000000; ++steps) {
    if (pc >= k.op.size()) emu::stop("bad jump");
    const auto& op = code[pc];
    const auto& d = op.site.dst;
    for (auto src : op.site.src)
      if (!defined[src]) emu::stop("undefined PTX register");
    for (unsigned j = 0; j < op.outputs; ++j) defined[d[j]] = 1;
    const auto& ids = op.operand;
    const Word a = reg[ids[0]], b = reg[ids[1]], c = reg[ids[2]], e = reg[ids[3]];
    const U x = a, y = b, z = c;
    const U ip = pc++;
    if (op.act == Act::If) {
      if (t.branch(ip, x)) pc = op.bias;
      continue;
    }
    if (op.site.kind <= Async || op.act == Act::ParamRead4 || op.act == Act::ParamRead8) {
      const auto n = op.size;
      const auto space = op.site.kind;
      const Word addr = (space == SharedLoad || space == SharedStore || space == SharedAtomic)
                            ? Word(U(a + op.bias))
                            : a + op.bias;
      if (addr % n) emu::stop("unaligned PTX access");
      Byte* ptr = nullptr;
      switch (op.site.kind) {
        case Move:
          if (addr > args.packed.size() || n > args.packed.size() - addr) emu::stop("parameter access");
          t.step(ip);
          break;
        case Async:
          memory.locate(a, n);
          t.copy(ip, a, U(b));
          emu::copy_async(checked(emu::B.sm, emu::B.sm_size, U(b), n), reinterpret_cast<Byte*>(a), n);
          continue;
        case Atomic: emu::stop("unsupported atomic");
        case Load:
        case Store:
          memory.locate(addr, n, op.site.kind == Store);
          ptr = reinterpret_cast<Byte*>(addr);
          t.access(ip, addr);
          break;
        case SharedLoad:
        case SharedStore:
        case SharedAtomic:
          ptr = checked(emu::B.sm, emu::B.sm_size, addr, n);
          t.access(ip, addr);
          break;
        case LocalLoad:
        case LocalStore:
          ptr = checked(local.data(), local.size(), addr, n);
          t.access(ip, addr);
          break;
        default: emu::stop("unclassified access");
      }
      switch (op.act) {
        case Act::GlobalRead1:
        case Act::GlobalRead2:
        case Act::GlobalRead4:
        case Act::GlobalRead8:
        case Act::SharedRead4:
        case Act::LocalRead4:
        case Act::ParamRead4:
        case Act::ParamRead8: {
          auto start = ptr ? ptr : args.packed.data() + addr;
          const unsigned each = n / op.outputs;
          for (unsigned j = 0; j < op.outputs; ++j) reg[d[j]] = fetch(start + each * j, each);
          break;
        }
        case Act::GlobalWrite4:
        case Act::SharedWrite4:
        case Act::LocalWrite4:
          for (unsigned j = 0; j < n / 4; ++j) put(ptr + j * 4, reg[ids[j + 1]], 4);
          break;
        case Act::SAdd:
        case Act::SMin: {
          const U old = fetch(ptr, 4);
          put(ptr, op.act == Act::SAdd ? U(old + y) : std::min(old, y), 4);
          reg[d[0]] = old;
          break;
        }
        default: emu::stop("unsupported memory op");
      }
      continue;
    }
    t.step(ip);
    Word val;
    switch (op.act) {
#define PTX_TRACE_OP(action, expr) \
  case Act::action: val = (expr); break
      PTX_TRACE_OP(Add, U(x + y));
      PTX_TRACE_OP(Sub, U(x - y));
      PTX_TRACE_OP(Add64, a + b);
      PTX_TRACE_OP(Sub64, a - b);
      PTX_TRACE_OP(And16, uint16_t(x & y));
      PTX_TRACE_OP(And32, x & y);
      PTX_TRACE_OP(And64, a & b);
      PTX_TRACE_OP(Or32, x | y);
      PTX_TRACE_OP(Or64, a | b);
      PTX_TRACE_OP(Xor32, x ^ y);
      PTX_TRACE_OP(Not, ~x);
      PTX_TRACE_OP(NotP, !x);
      PTX_TRACE_OP(Neg, 0u - x);
      PTX_TRACE_OP(Clz, x ? __builtin_clz(x) : 32);
      PTX_TRACE_OP(Pop, __builtin_popcount(x));
      PTX_TRACE_OP(Shl, y >= 32 ? 0u : x << y);
      PTX_TRACE_OP(Shr, y >= 32 ? 0u : x >> y);
      PTX_TRACE_OP(Shl64, y >= 64 ? 0ull : a << y);
      PTX_TRACE_OP(Shr64, y >= 64 ? 0ull : a >> y);
      PTX_TRACE_OP(Left, U(((Word(y) << 32) | x) << (z & 31) >> 32));
      PTX_TRACE_OP(Right, U(((Word(y) << 32) | x) >> (z & 31)));
      case Act::Div:
      case Act::Rem:
        if (!y) emu::stop("div.u32 or rem.u32 by zero");
        val = op.act == Act::Div ? x / y : x % y;
        break;
      case Act::Div64:
        if (!b) emu::stop("div.u64 by zero");
        val = a / b;
        break;
        PTX_TRACE_OP(Mul, x * y);
        PTX_TRACE_OP(Mul64, a * b);
        PTX_TRACE_OP(MulWide, Word(x) * y);
        PTX_TRACE_OP(Mad, x * y + z);
        PTX_TRACE_OP(Mad64, a * b + c);
        PTX_TRACE_OP(EqS16, uint16_t(x) == uint16_t(y));
        PTX_TRACE_OP(EqS32, x == y);
        PTX_TRACE_OP(EqS64, a == b);
        PTX_TRACE_OP(NeS16, uint16_t(x) != uint16_t(y));
        PTX_TRACE_OP(NeS32, x != y);
        PTX_TRACE_OP(NeS64, a != b);
        PTX_TRACE_OP(GeU32, x >= y);
        PTX_TRACE_OP(GeU64, a >= b);
        PTX_TRACE_OP(GtU32, x > y);
        PTX_TRACE_OP(GtU64, a > b);
        PTX_TRACE_OP(GtS32, int32_t(x) > int32_t(y));
        PTX_TRACE_OP(LeU32, x <= y);
        PTX_TRACE_OP(LeU64, a <= b);
        PTX_TRACE_OP(LtU32, x < y);
        PTX_TRACE_OP(LtU64, a < b);
        PTX_TRACE_OP(LtS32, int32_t(x) < int32_t(y));
        PTX_TRACE_OP(Max, std::max(x, y));
        PTX_TRACE_OP(Max64, std::max(a, b));
        PTX_TRACE_OP(Min, std::min(x, y));
        PTX_TRACE_OP(Min64, std::min(a, b));
        PTX_TRACE_OP(Mov32, x);
        PTX_TRACE_OP(Mov64, a);
        PTX_TRACE_OP(High16, x >> 16);
        PTX_TRACE_OP(Narrow8, uint8_t(x));
        PTX_TRACE_OP(Narrow16, uint16_t(x));
        PTX_TRACE_OP(Pack, x | (Word(y) << 32));
        PTX_TRACE_OP(Select, z ? x : y);
        PTX_TRACE_OP(Select64, z ? a : b);
        PTX_TRACE_OP(Half, u(emu::float_of_half(x)));
        PTX_TRACE_OP(Fp8, emu::cvt_rn_f16x2_e4m3x2(x));
        PTX_TRACE_OP(Fp4, emu::cvt_rn_f16x2_e2m1x2(x));
        PTX_TRACE_OP(MaxF, (emu::ptx::extremum_lane<23, 2, true, false, false, false, U>(x, y, 0)));
        PTX_TRACE_OP(AddF, u(emu::add_rn(f(x), f(y))));
        PTX_TRACE_OP(MulF, u(emu::mul_rn(f(x), f(y))));
        PTX_TRACE_OP(FmaF, u(emu::fma_rn(f(x), f(y), f(z))));
      // Cache policies are opaque, valid only as trailing load operands.
      // No policy bits are materialized or accessible to a traced program.
      case Act::Policy: continue;
      case Act::Unpack:
        reg[d[0]] = x;
        reg[d[1]] = U(a >> 32);
        continue;
      case Act::Jump: pc = op.bias; continue;
      case Act::Return: return;
      case Act::GridDependency: emu::ptx::grid_dependency(); continue;  // isolated, serialized launches only
      case Act::BlockSync: emu::block_barrier(&op); continue;
      case Act::WarpSync: emu::warp_barrier(&op, UINT32_MAX); continue;
      case Act::AsyncCommit: emu::copies_commit(); continue;
      case Act::Wait0: emu::copies_wait<0>(); continue;
      case Act::Wait1: emu::copies_wait<1>(); continue;
      case Act::Ballot:
      case Act::Any:
      case Act::ReduceMin: {
        emu::ptx::members(y, &op, "warp member mismatch");
        if (op.act == Act::ReduceMin)
          val = emu::ptx::reduction<emu::Reduce::min_u32>(y, x);
        else if (op.act == Act::Ballot)
          val = emu::ptx::vote<emu::ptx::Vote::ballot>(y, x);
        else
          val = emu::ptx::vote<emu::ptx::Vote::any>(y, x);
        break;
      }
      case Act::Bfly:
      case Act::Idx:
      case Act::Up: {
        emu::ptx::members(U(e), &op, "shuffle member mismatch");
        using S = emu::ptx::Shuffle;
        auto v = op.act == Act::Bfly  ? emu::ptx::exchange<S::bfly>(e, x, y, z, "bfly")
                 : op.act == Act::Idx ? emu::ptx::exchange<S::idx>(e, x, y, z, "index")
                                      : emu::ptx::exchange<S::up>(e, x, y, z, "up");
        reg[d[0]] = v.word;
        reg[d[1]] = v.valid;
        continue;
      }
      default: emu::stop("unclassified instruction");
#undef PTX_TRACE_OP
    }
    reg[d[0]] = val;
  }
  emu::stop("instruction budget");
}

// The lane recorder expects an ordinary one-dimensional serial launch with
// independent blocks. Check geometry before replacing shared storage. Restore
// the caller's region even if stream serialization later throws.
inline void run(std::ostream& out, const std::string& name, const Arguments& args, const Buffers& memory,
                unsigned blocks, unsigned lanes, unsigned regs, unsigned shared, unsigned dynamic = 0,
                const std::string& launch = "stream", std::ostream* visits = nullptr) {
  const auto& k = args.program;
  if (args.used != k.params.size() || !lanes || lanes > k.maxntid || lanes > 1024 || !blocks || !regs ||
      regs > 255 || shared < k.scratch || shared > 101376 || (k.dynamic && (!dynamic || shared)) ||
      dynamic > 101376 - shared)
    throw std::invalid_argument("PTX trace geometry, resources or parameter count");
  if (emu::B.cur) emu::stop("nested PTX replay");
  std::vector<Site> sites;
  for (const auto& op : k.op) sites.push_back(op.site);
  Grid trace(std::move(sites), blocks, lanes, memory.buffers(), visits != nullptr);
  struct Restore {
    Byte* sm = emu::B.sm;
    size_t capacity = emu::B.sm_cap;
    ~Restore() { emu::shared_region(sm, capacity); }
  } restore;
  alignas(128) static thread_local Byte scratch[128 * 1024];
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(dim3(blocks), dim3(lanes), shared + dynamic,
                [&]() { execute(trace.lane(emu::B.idx.x, emu::B.cur->tid.x), args, memory); });
  trace.write(out, name, regs, shared, dynamic, launch);
  if (visits) trace.write_visits(*visits, k.digest);
}
}  // namespace emu::ptx_trace
