// SPDX-License-Identifier: Apache-2.0
// Opt in per translation unit. Nothing is linked into the ordinary simulator.
#ifndef CUDA_EMULATOR_PTX_TRACE_COUNTERS_H
#define CUDA_EMULATOR_PTX_TRACE_COUNTERS_H

#if !defined(CUDA_EMULATOR_PTX_TRACE) || !CUDA_EMULATOR_PTX_TRACE
#define CUDA_EMULATOR_PTX_COUNT(...) ((void)0)
#else
#define CUDA_EMULATOR_PTX_COUNT(...) do { __VA_ARGS__; } while (0)

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace emu::ptx_trace {

// An event is one instruction at the level being profiled, never an invocation
// of the implementation of the operation on the host. A tensor event is one
// warp matrix instruction. An async event names both the read and the write.
enum Kind : unsigned {
  Load, Store, SharedLoad, SharedStore, Atomic, SharedAtomic, LocalLoad, LocalStore, Async,
  Commit, Wait, BlockBarrier, WarpBarrier, Fence, Control, Branch, Move, Logic, Predicate,
  Integer, Multiply, Wide, Divide, Float, Fma, Double, Convert, Special, Shuffle, Vote,
  Tensor16, Tensor8, Tensor4Mixed, Kinds
};
inline constexpr const char* names[] = {
  "load", "store", "shared_load", "shared_store", "atomic", "shared_atomic", "local_load", "local_store",
  "async", "commit", "wait", "block_barrier", "warp_barrier", "fence", "control", "branch", "move", "logic",
  "predicate", "integer", "multiply", "wide", "divide", "float", "fma", "double", "convert", "special",
  "shuffle", "vote", "tensor16", "tensor8", "tensor4mixed"
};
static_assert(sizeof(names) / sizeof(*names) == Kinds);

using Count = std::uint64_t;
using Mask = std::uint32_t;
using Mix = std::array<Count, Kinds>;

struct Site {
  Kind kind;
  unsigned bytes = 0;
  // Optional data-flow tags. Zero means no register. Forward only true
  // register dependencies, without counting literal operands or stores.
  std::array<unsigned, 4> dst{};
  std::array<unsigned, 5> src{};
};

struct Chain {
  unsigned global = 0, shared = 0, arithmetic = 0, exchange = 0, tensor = 0;
  void join(const Chain& v) {
    global = std::max(global, v.global);
    shared = std::max(shared, v.shared);
    arithmetic = std::max(arithmetic, v.arithmetic);
    exchange = std::max(exchange, v.exchange);
    tensor = std::max(tensor, v.tensor);
  }
};

struct Totals {
  Mix warps{}, lanes{};
  Count read = 0, written = 0, read_sectors = 0, write_sectors = 0;
  Count unique_read = 0, unique_write = 0, excess_sectors = 0, uncoalesced = 0;
  Count read_lines = 0, write_lines = 0, local_read = 0, local_write = 0;
  Count shared_read = 0, shared_write = 0, waves = 0, bank_extra = 0, bank_peak = 0;
  Count atomic_excess = 0, shared_atomic_excess = 0, divergent = 0, splits = 0;
  Chain longest{};
  Count warp_max = 0;

  void write(std::ostream& out) const {
    auto mix = [&](const Mix& v) {
      out << '{';
      for (unsigned i = 0; i < Kinds; ++i) out << (i ? ",\"" : "\"") << names[i] << "\":" << v[i];
      out << '}';
    };
    out << "{\"warps\":";
    mix(warps);
    out << ",\"lanes\":";
    mix(lanes);
#define CUDA_PTX_TRACE_FIELD(x) out << ",\"" #x "\":" << x
    CUDA_PTX_TRACE_FIELD(read); CUDA_PTX_TRACE_FIELD(written); CUDA_PTX_TRACE_FIELD(read_sectors); CUDA_PTX_TRACE_FIELD(write_sectors);
    CUDA_PTX_TRACE_FIELD(unique_read); CUDA_PTX_TRACE_FIELD(unique_write); CUDA_PTX_TRACE_FIELD(excess_sectors);
    CUDA_PTX_TRACE_FIELD(uncoalesced); CUDA_PTX_TRACE_FIELD(read_lines); CUDA_PTX_TRACE_FIELD(write_lines);
    CUDA_PTX_TRACE_FIELD(local_read); CUDA_PTX_TRACE_FIELD(local_write); CUDA_PTX_TRACE_FIELD(shared_read);
    CUDA_PTX_TRACE_FIELD(shared_write); CUDA_PTX_TRACE_FIELD(waves); CUDA_PTX_TRACE_FIELD(bank_extra);
    CUDA_PTX_TRACE_FIELD(bank_peak); CUDA_PTX_TRACE_FIELD(atomic_excess); CUDA_PTX_TRACE_FIELD(shared_atomic_excess);
    CUDA_PTX_TRACE_FIELD(divergent); CUDA_PTX_TRACE_FIELD(splits); CUDA_PTX_TRACE_FIELD(warp_max);
    CUDA_PTX_TRACE_FIELD(longest.global); CUDA_PTX_TRACE_FIELD(longest.shared); CUDA_PTX_TRACE_FIELD(longest.arithmetic);
    CUDA_PTX_TRACE_FIELD(longest.exchange); CUDA_PTX_TRACE_FIELD(longest.tensor);
#undef CUDA_PTX_TRACE_FIELD
    out << '}';
  }
};

// The lane's ordered dynamic path. Keep a run of consecutive sites together
// even across calls to the emulator's warp and block rendezvous.
class Thread {
  friend class Block;
  struct Run { unsigned begin, end; bool taken; };
  std::vector<Run> path;
  std::vector<Count> addresses;
  const std::vector<Site>* code = nullptr;

  void record(unsigned pc, unsigned n, bool branch, bool taken) {
    if (!code || pc >= code->size()) throw std::out_of_range("counter site");
    const auto kind = (*code)[pc].kind;
    const unsigned need = (kind <= Async) + unsigned(kind == Async);
    if (n != need || branch != (kind == Branch))
      throw std::invalid_argument("counter event does not match site");
    if (!path.empty() && path.back().end == pc && !path.back().taken) {
      ++path.back().end;
      path.back().taken = taken;
    } else {
      path.push_back({pc, pc + 1, taken});
    }
  }

public:
  void step(unsigned pc) { record(pc, 0, false, false); }
  bool branch(unsigned pc, bool taken) {
    record(pc, 0, true, taken);
    return taken;
  }
  void access(unsigned pc, Count byte_address) {
    record(pc, 1, false, false);
    addresses.push_back(byte_address);
  }
  void copy(unsigned pc, Count source, Count destination) {
    record(pc, 2, false, false);
    addresses.push_back(source);
    addresses.push_back(destination);
  }
};

// An optional consumer sees one 32-byte sector per warp request in each
// direction. The phase counts preceding CTA barriers in the issuing warp.
// This is a deterministic ordering aid, not a hardware timestamp.
struct Sectors {
  virtual void touch(unsigned warp, unsigned phase, bool store, Count sector) = 0;
  // Observe one issued site with its active lanes. Taken is zero except
  // on a branch. This hook enables optional compiler line attribution.
  virtual void issue(unsigned /*warp*/, unsigned /*phase*/, unsigned /*pc*/,
                     Mask /*active*/, Mask /*taken*/) {}
  virtual ~Sectors() = default;
};

class Block {
  using Addresses = std::array<Count, 32>;
  const std::vector<Site> code;
  std::vector<Thread> threads;
  unsigned registers = 0;

  static unsigned pop(Mask mask) { return __builtin_popcount(mask); }
  static unsigned next(Mask& mask) {
    const unsigned i = __builtin_ctz(mask);
    mask &= mask - 1;
    return i;
  }

  // Distinct touched byte ranges per transaction. Broadcasts increase the
  // requested bytes but only consume their actual span in a sector.
  static void global(Totals& t, unsigned warp, unsigned phase, Kind kind, unsigned bytes,
                     Mask mask, const Addresses& address, Sectors* sectors) {
    Count ranges[32];
    unsigned n = 0;
    for (Mask m = mask; m;) ranges[n++] = address[next(m)];
    std::sort(ranges, ranges + n);
    unsigned used = 0, lines = 0, unique = 0;
    const bool load = kind != Store, store = kind == Store || kind == Atomic;
    for (unsigned j = 0; j < n; ++j) {
      const auto a = ranges[j];
      if (!j || a / 128 != ranges[j - 1] / 128) ++lines;
      if (!j || a != ranges[j - 1]) unique += bytes;
      else if (kind == Atomic) ++t.atomic_excess;
      if (!j || a / 32 != ranges[j - 1] / 32) {
        ++used;
        if (sectors && load) sectors->touch(warp, phase, false, a / 32);
        if (sectors && store) sectors->touch(warp, phase, true, a / 32);
      }
    }
    const unsigned extra = used - (unique + 31) / 32;
    t.excess_sectors += extra;
    t.uncoalesced += extra != 0;
    if (load) {
      t.read += n * bytes; t.read_sectors += used; t.read_lines += lines; t.unique_read += unique;
    }
    if (store) {
      t.written += n * bytes; t.write_sectors += used; t.write_lines += lines; t.unique_write += unique;
    }
  }

  // A wide warp access splits into 128-byte subrequests before looking
  // for conflicts. Four-byte words in one bank serialize. Several readers
  // of one word need only one service. Atomic updates keep multiplicity.
  static void shared(Totals& t, Kind kind, unsigned bytes, Mask mask, const Addresses& address) {
    if (kind == SharedLoad || kind == SharedAtomic) t.shared_read += bytes * pop(mask);
    if (kind != SharedLoad) t.shared_write += bytes * pop(mask);
    const unsigned group = std::min(32u, 128 / bytes);
    const Mask segment = UINT32_MAX >> (32 - group);
    for (unsigned start = 0; start < 32; start += group) {
      Mask part = mask & (segment << start);
      if (!part) continue;
      unsigned head[32] = {}, length[32] = {}, prior[33] = {};
      Count word[33];
      unsigned used = 0, depth = 1;
      while (part) {
        const Count base = address[next(part)] / 4;
        for (unsigned j = 0; j < (bytes + 3) / 4; ++j) {
          const Count w = base + j;
          const unsigned bank = w & 31;
          unsigned k = head[bank];
          while (k && word[k] != w) k = prior[k];
          if (k && kind != SharedAtomic) continue;
          if (k) ++t.shared_atomic_excess;
          prior[++used] = head[bank]; word[used] = w; head[bank] = used;
          depth = std::max(depth, ++length[bank]);
        }
      }
      ++t.waves;
      t.bank_extra += depth - 1;
      t.bank_peak = std::max(t.bank_peak, Count(depth));
    }
  }

  static void dependencies(const Site& s, std::vector<Chain>& state, Chain& longest) {
    if (!s.dst[0]) return;
    Chain x;
    for (auto v : s.src) if (v) x.join(state[v]);
    switch (s.kind) {
      case Load: case Atomic: case LocalLoad: ++x.global; break;
      case SharedLoad: case SharedAtomic: ++x.shared; break;
      case Vote: case Shuffle: ++x.exchange; break;
      case Tensor16: case Tensor8: case Tensor4Mixed: ++x.tensor; break;
      case Move: break;
      default: ++x.arithmetic;
    }
    longest.join(x);
    for (auto v : s.dst) if (v) state[v] = x;
  }

  void warp_totals(Totals& t, unsigned warp, Sectors* sectors) const {
    const Thread* lane = threads.data() + warp * 32;
    const unsigned n = std::min(32u, unsigned(threads.size()) - warp * 32);
    std::array<std::size_t, 32> path{}, addr{};
    std::array<unsigned, 32> pos{};
    std::vector<Chain> regs(registers + 1);
    unsigned phase = 0;
    Count issues = 0;
    const unsigned done = std::numeric_limits<unsigned>::max();
    for (unsigned i = 0; i < n; ++i) pos[i] = lane[i].path.empty() ? done : lane[i].path[0].begin;
    // A structured-branch SIMT estimate. Follow the lowest pending PC until
    // the next join/split. Physical lane scheduling is deliberately unchanged.
    for (;;) {
      const unsigned pc = *std::min_element(pos.begin(), pos.begin() + n);
      if (pc == done) break;
      Mask active = 0, taken = 0;
      unsigned end = done;
      for (unsigned i = 0; i < n; ++i) {
        if (pos[i] != pc) { end = std::min(end, pos[i]); continue; }
        active |= Mask(1) << i;
        end = std::min(end, lane[i].path[path[i]].end);
      }
      for (Mask m = active; m;) {
        const unsigned i = next(m);
        const auto& run = lane[i].path[path[i]];
        pos[i] = end;
        if (end != run.end) continue;
        if (run.taken) taken |= Mask(1) << i;
        pos[i] = ++path[i] == lane[i].path.size() ? done : lane[i].path[path[i]].begin;
      }
      const unsigned count = pop(active);
      issues += end - pc;
      if (count < n) t.splits += end - pc;
      for (unsigned ip = pc; ip < end; ++ip) {
        const Site& s = code[ip];
        const Kind k = s.kind;
        ++t.warps[k]; t.lanes[k] += count;
        dependencies(s, regs, t.longest);
        const Mask jumped = k == Branch && ip + 1 == end ? taken : 0;
        if (jumped && jumped != active) ++t.divergent;
        if (sectors) sectors->issue(warp, phase, ip, active, jumped);
        if (k == BlockBarrier) ++phase;
        if (k > Async) continue;
        Addresses a{}, b{};
        for (Mask m = active; m;) {
          const unsigned i = next(m);
          a[i] = lane[i].addresses[addr[i]++];
          if (k == Async) b[i] = lane[i].addresses[addr[i]++];
          if ((a[i] | b[i]) % s.bytes) throw std::invalid_argument("misaligned counter address");
        }
        if (k == Load || k == Store || k == Atomic || k == Async)
          global(t, warp, phase, k, s.bytes, active, a, sectors);
        if (k == SharedLoad || k == SharedStore || k == SharedAtomic || k == Async)
          shared(t, k, s.bytes, active, k == Async ? b : a);
        if (k == LocalLoad) t.local_read += s.bytes * count;
        if (k == LocalStore) t.local_write += s.bytes * count;
      }
    }
    t.warp_max = std::max(t.warp_max, issues);
  }

public:
  // Site numbers are in program order. Use one recorder per block,
  // even when recording concurrent blocks.
  Block(std::vector<Site> sites, unsigned size) : code(std::move(sites)) {
    if (!size || size > 1024 || code.empty() || code.size() >= UINT32_MAX)
      throw std::invalid_argument("counter block dimensions or sites");
    for (const Site& s : code) {
      if (s.kind >= Kinds || (s.kind <= Async ? (!s.bytes || s.bytes > 16 || (s.bytes & (s.bytes - 1))) : s.bytes != 0))
        throw std::invalid_argument("unknown counter kind or width");
      bool gap = false;
      for (auto v : s.dst) {
        if (gap && v) throw std::invalid_argument("nonconsecutive counter destinations");
        gap = !v;
        registers = std::max(registers, v);
      }
      for (auto v : s.src) registers = std::max(registers, v);
    }
    if (registers > 65535) throw std::invalid_argument("counter register number");
    threads.resize(size);
    for (auto& th : threads) th.code = &code;
  }
  Block(const Block&) = delete;
  Block& operator=(const Block&) = delete;
  Thread& lane(unsigned i) { return threads.at(i); }
  Totals totals(Sectors* sectors = nullptr) const {
    Totals t;
    for (unsigned w = 0; w * 32 < threads.size(); ++w) warp_totals(t, w, sectors);
    return t;
  }
};

}  // namespace emu::ptx_trace
#endif  // CUDA_EMULATOR_PTX_TRACE
#endif
