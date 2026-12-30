// SPDX-License-Identifier: Apache-2.0
// Optional complete-grid collector for a serial sequence of simulator blocks.
#ifndef CUDA_EMULATOR_PTX_TRACE_GRID_H
#define CUDA_EMULATOR_PTX_TRACE_GRID_H
#include "counters.h"
#if defined(CUDA_EMULATOR_PTX_TRACE) && CUDA_EMULATOR_PTX_TRACE

#include <memory>
#include <string>
#include <unordered_map>

namespace emu::ptx_trace {

struct Allocation {
  std::string name;
  const void* begin;
  Count size;
};

inline void check_name(const std::string& name) {
  if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                              "0123456789._-") != std::string::npos)
    throw std::invalid_argument("invalid counter name");
}

// Optional sector history. Discard lane addresses after folding each block.
// Keep contiguous sector runs and sparse pages of last reference indices.
// Only counts, never pointer values, are emitted.
class Reuse : public Sectors {
  static constexpr unsigned id_bits = 6, offset_bits = 27;
  static constexpr Count offset_mask = (Count(1) << offset_bits) - 1;
  struct Segment {
    Count start;
    unsigned length;
  };
  struct Traffic {
    Count requests = 0, block_unique = 0, intervals = 0, distinct = 0;
    std::array<Count, 48> histogram{};
  };
  std::vector<Allocation> buffers;
  std::vector<Traffic> traffic;
  std::vector<Count> current;
  std::vector<std::vector<Segment>> blocks;

public:
  explicit Reuse(std::vector<Allocation> allocations) : buffers(std::move(allocations)) {
    if (buffers.empty() || buffers.size() > (1u << id_bits))
      throw std::invalid_argument("counter allocation count");
    for (const auto& a : buffers) {
      check_name(a.name);
      auto start = reinterpret_cast<std::uintptr_t>(a.begin);
      if (!start || start % 32 || !a.size || a.size > 32 * (offset_mask + 1) || start + a.size < start)
        throw std::invalid_argument("empty, unaligned or oversized allocation");
      for (const auto& b : buffers) {
        if (&b == &a) break;
        auto other = reinterpret_cast<std::uintptr_t>(b.begin);
        if (a.name == b.name || (start < other + b.size && other < start + a.size))
          throw std::invalid_argument("ambiguous counter allocation");
      }
    }
    traffic.resize(buffers.size() * 2);
  }

  void touch(unsigned, unsigned phase, bool store, Count sector) override {
    if (phase >= (1u << 28)) throw std::length_error("too many counter phases");
    for (unsigned i = 0; i < buffers.size(); ++i) {
      const auto& a = buffers[i];
      const Count offset = sector - reinterpret_cast<std::uintptr_t>(a.begin) / 32;
      if (offset >= (a.size + 31) / 32) continue;
      const unsigned id = 2 * i + unsigned(store);
      ++traffic[id].requests;
      current.push_back((((Count(phase) << (id_bits + 1)) | id) << offset_bits) | offset);
      return;
    }
    throw std::invalid_argument("unknown global sector");
  }

  void finish_block() {
    auto merge = [&] {
      std::sort(current.begin(), current.end());
      current.erase(std::unique(current.begin(), current.end()), current.end());
    };
    merge();
    auto& runs = blocks.emplace_back();
    for (Count& v : current) {
      const unsigned id = (v >> offset_bits) & ((1u << (id_bits + 1)) - 1);
      ++traffic[id].intervals;
      if (!runs.empty() && (v & offset_mask) && runs.back().start + runs.back().length == v)
        ++runs.back().length;
      else
        runs.push_back({v, 1});
      v &= (Count(1) << (offset_bits + id_bits + 1)) - 1;
    }
    merge();
    for (Count v : current) ++traffic[v >> offset_bits].block_unique;
    current.clear();
  }

  void write(std::ostream& out) const {
    // Interleave CTAs by barrier epoch, then by block number. A bucket counts
    // references to phase-distinct sectors since the most recent reference.
    if (!current.empty()) throw std::logic_error("unfinished block");
    constexpr unsigned page_bits = 9, shift = offset_bits + id_bits + 1;
    using Page = std::array<std::uint32_t, 1u << page_bits>;
    std::vector<std::unordered_map<unsigned, Page>> last(traffic.size());
    std::vector<std::size_t> pos(blocks.size());
    auto data = traffic;
    Count time = 0;
    while (true) {
      unsigned phase = UINT32_MAX;
      for (std::size_t i = 0; i < blocks.size(); ++i)
        if (pos[i] < blocks[i].size())
          phase = std::min(phase, unsigned(blocks[i][pos[i]].start >> shift));
      if (phase == UINT32_MAX) break;
      const Count first = time;
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        while (pos[i] < blocks[i].size()) {
          const auto& r = blocks[i][pos[i]];
          if ((r.start >> shift) != phase) break;
          ++pos[i];
          const unsigned id = (r.start >> offset_bits) & ((1u << (id_bits + 1)) - 1);
          auto& record = data[id];
          Count a = r.start & offset_mask;
          const Count end = a + r.length;
          while (a < end) {
            auto& page = last[id][a >> page_bits];
            const Count edge = std::min(end, ((a >> page_bits) + 1) << page_bits);
            for (; a < edge; ++a) {
              auto& previous = page[a & ((1u << page_bits) - 1)];
              if (previous) {
                unsigned bucket = previous > first ? 0u : 64u - __builtin_clzll(time + 1 - previous);
                ++record.histogram[bucket];
              } else {
                ++record.distinct;
              }
              if (++time > UINT32_MAX) throw std::length_error("counter history exhausted");
              previous = std::uint32_t(time);
            }
          }
        }
      }
    }
    out << '[';
    bool first = true;
    for (unsigned id = 0; id < data.size(); ++id) {
      const auto& r = data[id];
      if (!r.requests) continue;
      const auto& buf = buffers[id / 2];
      if (!first) out << ',';
      first = false;
      out << "{\"name\":\"" << buf.name << "\",\"size\":" << buf.size << ",\"write\":" << id % 2
          << ",\"requests\":" << r.requests << ",\"block_unique\":" << r.block_unique
          << ",\"intervals\":" << r.intervals << ",\"distinct\":" << r.distinct << ",\"reuse\":[";
      for (unsigned b = 0; b < r.histogram.size(); ++b) out << (b ? "," : "") << r.histogram[b];
      out << "]}";
    }
    out << ']';
  }
};

// Used by a host adapter or by a generated instrumentation pass. Record the
// lane's program order, even when the simulator switches fibers. Finish and
// serialize only after a successful launch. Separate Grid for each launch.
class Grid {
  // The program-counter side stream is independent of address reuse. It
  // can be omitted without changing any of the ordinary grid counters.
  struct Observer : Sectors {
    std::vector<std::array<Count, 3>> visits;
    Reuse* history = nullptr;

    void touch(unsigned warp, unsigned epoch, bool store, Count sector) override {
      if (history) history->touch(warp, epoch, store, sector);
    }

    void issue(unsigned, unsigned, unsigned pc, Mask active, Mask jumped) override {
      if (visits.empty()) return;
      auto& v = visits.at(pc);
      ++v[0];
      v[1] += __builtin_popcount(active);
      v[2] += jumped && active != jumped;
    }
  } observer;
  std::vector<Site> sites;
  unsigned size, threads;
  std::unique_ptr<Reuse> history;
  std::unique_ptr<Block> block;
  std::vector<Totals> results;

  void flush() {
    results.push_back(block->totals(&observer));
    if (history) history->finish_block();
    block.reset();
  }

public:
  Grid(std::vector<Site> code, unsigned blocks, unsigned lanes, std::vector<Allocation> buffers = {},
       bool count_sites = false)
      : sites(std::move(code)), size(blocks), threads(lanes) {
    if (!size || size > 0x7fffffffu) throw std::invalid_argument("invalid grid size");
    block = std::make_unique<Block>(sites, threads);
    if (!buffers.empty()) history = std::make_unique<Reuse>(std::move(buffers));
    observer.history = history.get();
    if (count_sites) observer.visits.resize(sites.size());
  }

  void write_visits(std::ostream& out, const char* digest) const {
    if (block || observer.visits.empty()) throw std::logic_error("missing or incomplete site counts");
    out << digest << '\n';
    for (const auto& v : observer.visits) out << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
    if (!out) throw std::runtime_error("site-count output");
  }

  Thread& lane(unsigned cta, unsigned tid) {
    if (!block || cta >= size || cta < results.size() || cta > results.size() + 1)
      throw std::logic_error("expected sequential grid");
    if (cta != results.size()) {
      flush();
      block = std::make_unique<Block>(sites, threads);
    }
    return block->lane(tid);
  }

  void write(std::ostream& out, const std::string& kernel, unsigned registers, unsigned shared,
             unsigned dynamic = 0, const std::string& launch = "stream") {
    check_name(kernel);
    if (launch != "stream" && launch != "graph" && launch != "dependent" && launch != "graph_dependent")
      throw std::invalid_argument("unknown launch type");
    if (!block || results.size() + 1 != size) throw std::logic_error("incomplete or consumed grid");
    flush();
    for (const auto& r : results) if (!r.warp_max) throw std::logic_error("empty block");
    out << "{\"kernel\":\"" << kernel << "\",\"blocks\":" << size << ",\"threads\":" << threads
        << ",\"shared\":" << shared << ",\"dynamic\":" << dynamic << ",\"registers\":" << registers
        << ",\"launch\":\"" << launch << "\",\"sample\":[";
    for (std::size_t n = 0; n < results.size(); ++n) {
      out << (n ? "," : "") << "{\"cta\":" << n << ",\"counts\":";
      results[n].write(out);
      out << '}';
    }
    out << ']';
    if (history) {
      out << ",\"regions\":";
      history->write(out);
    }
    out << "}\n";
    if (!out) throw std::runtime_error("counter output");
  }
};

}  // namespace emu::ptx_trace
#endif
#endif
