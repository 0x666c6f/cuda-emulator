// SPDX-License-Identifier: Apache-2.0
#include "../grid.h"
#include <iostream>
#include <random>
#include <set>
#include <sstream>

namespace {
using namespace emu::ptx_trace;
void check(bool ok, int line) {
  if (!ok) {
    std::cerr << "counter check failed at line " << line << '\n';
    std::exit(2);
  }
}
#define REQUIRE(x) check((x), __LINE__)
template<class F> void reject(F fn) {
  try {
    fn();
  } catch (const std::logic_error&) {
    return;
  }
  REQUIRE(false);
}

struct Monitor : Sectors {
  std::vector<std::array<unsigned, 5>> visits;
  std::vector<std::array<Count, 4>> transactions;
  void issue(unsigned warp, unsigned phase, unsigned pc, Mask active, Mask taken) override {
    visits.push_back({warp, phase, pc, active, taken});
  }
  void touch(unsigned warp, unsigned phase, bool store, Count sector) override {
    transactions.push_back({warp, phase, store, sector});
  }
};

void control() {
  Block b({{Load, 4, {1}}, {Load, 4, {2}, {1}}, {Branch}, {Integer, 0, {3}, {2}},
           {Fma, 0, {4}, {3}}, {BlockBarrier}, {Store, 4}, {Fence}, {WarpBarrier}}, 48);
  for (int i = 47; i >= 0; --i) {
    Thread& t = b.lane(i);
    t.access(0, 4 * i);
    t.access(1, 0);
    if (!t.branch(2, (i & 1) != 0)) t.step(3);
    t.step(4);
    t.step(5);
    t.access(6, 4 * i);
    t.step(7);
    t.step(8);
  }
  Monitor sink;
  auto r = b.totals(&sink);
  REQUIRE(r.divergent == 2 && r.splits == 2 && r.warp_max == 9);
  REQUIRE(r.warps[BlockBarrier] == 2 && r.warps[Fence] == 2 && r.lanes[WarpBarrier] == 48);
  REQUIRE(r.warps[Integer] == 2 && r.lanes[Integer] == 24);
  REQUIRE(r.read == 384 && r.unique_read == 200 && r.read_sectors == 8);
  REQUIRE(r.read_lines == 4 && r.written == 192 && r.write_sectors == 6);
  REQUIRE(r.longest.global == 2 && r.longest.arithmetic == 2);
  REQUIRE(sink.visits.size() == 18 && sink.visits.at(2)[4] == 0xaaaaaaaau);
  REQUIRE(sink.visits.at(3)[3] == 0x55555555u && sink.visits.at(4)[3] == UINT32_MAX);
  REQUIRE(sink.transactions.size() == 14 && sink.transactions.at(5)[1] == 1);
  REQUIRE(sink.transactions.at(5)[2] == 1 && sink.transactions.at(6)[3] == 1);
  REQUIRE(b.totals().read == r.read);
  Block loop({{Integer, 0, {1}, {1}}, {Branch}, {Control}}, 32);
  for (unsigned i = 0; i < 32; ++i) {
    Thread& t = loop.lane(i);
    for (unsigned j = 0; j <= (i & 3); ++j) {
      t.step(0);
      t.branch(1, j < (i & 3));
    }
    t.step(2);
  }
  r = loop.totals();
  REQUIRE(r.warps[Integer] == 4 && r.lanes[Integer] == 80 && r.warps[Control] == 1);
  REQUIRE(r.divergent == 3 && r.splits == 6 && r.longest.arithmetic == 4);
}

void special() {
  Block b({{Async, 16}, {Commit}, {Wait}, {SharedLoad, 16}, {SharedAtomic, 4}, {Atomic, 4},
           {Tensor16, 0, {1, 2, 3, 4}}, {Tensor8, 0, {1}, {4}}, {Tensor4Mixed, 0, {1}, {1}},
           {Vote, 0, {2}}, {Shuffle, 0, {2}, {2}}, {LocalLoad, 2}, {LocalStore, 4}}, 32);
  for (unsigned i = 0; i < 32; ++i) {
    auto& t = b.lane(i);
    t.copy(0, 16 * i, 16 * i);
    t.step(1);
    t.step(2);
    t.access(3, 16 * i);
    t.access(4, 0);
    t.access(5, 0);
    for (unsigned pc = 6; pc <= 10; ++pc) t.step(pc);
    t.access(11, 0);
    t.access(12, 4);
  }
  auto r = b.totals();
  REQUIRE(r.read == 640 && r.read_sectors == 17 && r.written == 128 && r.write_sectors == 1);
  REQUIRE(r.shared_read == 640 && r.shared_write == 640 && r.waves == 9);
  REQUIRE(r.atomic_excess == 31 && r.shared_atomic_excess == 31);
  REQUIRE(r.bank_peak == 32 && r.bank_extra == 31);
  REQUIRE(r.local_read == 64 && r.local_write == 128);
  REQUIRE(r.longest.exchange == 2 && r.longest.tensor == 3);
  REQUIRE(r.warps[Tensor16] == 1 && r.warps[Tensor8] == 1 && r.warps[Tensor4Mixed] == 1);
  REQUIRE(r.warps[Async] == 1 && r.warps[Commit] == 1 && r.warps[Wait] == 1);
}

void independent() {
  // Byte sets and per-bank word sets provide a deliberately different oracle.
  std::mt19937 rng(12345);
  unsigned wrong_control = 0;
  for (unsigned size : {1u, 2u, 4u, 8u, 16u}) {
    for (unsigned trial = 0; trial < 240; ++trial) {
      Block b({{Load, size}, {SharedLoad, size}}, 32);
      std::set<unsigned> bytes, sectors, lines;
      unsigned active = 0, extra = 0, peak = 0, waves = 0;
      const unsigned segment = std::min(32u, 128 / size);
      for (unsigned first = 0; first < 32; first += segment) {
        std::set<unsigned> banks[32];
        for (unsigned j = first; j < first + segment; ++j) {
          if (j && !(rng() & 1)) continue;
          const unsigned a = trial % 7 == 0 ? 0u : (rng() & 255) * size;
          ++active;
          b.lane(j).access(0, a);
          b.lane(j).access(1, a);
          for (unsigned offset = a; offset < a + size; ++offset) {
            bytes.insert(offset);
            sectors.insert(offset / 32);
            lines.insert(offset / 128);
            banks[(offset / 4) % 32].insert(offset / 4);
          }
        }
        unsigned high = 0;
        for (const auto& bank : banks) high = std::max(high, unsigned(bank.size()));
        if (high) {
          ++waves;
          extra += high - 1;
          peak = std::max(peak, high);
        }
      }
      auto r = b.totals();
      REQUIRE(r.read == active * size && r.shared_read == active * size);
      REQUIRE(r.read_sectors == sectors.size() && r.read_lines == lines.size());
      REQUIRE(r.unique_read == bytes.size() && r.excess_sectors == sectors.size() - (bytes.size() + 31) / 32);
      REQUIRE(r.uncoalesced == (r.excess_sectors > 0));
      REQUIRE(r.bank_extra == extra && r.bank_peak == peak && r.waves == waves);
      wrong_control += r.read_sectors != (r.read + 31) / 32;
    }
  }
  REQUIRE(wrong_control > 1000);
  std::cout << "1200 byte-set cases, wrong packing rejected " << wrong_control << '\n';
}

void refuse() {
  reject([] { Block b({}, 8); });
  reject([] { Block b({{Load, 3}}, 32); });
  reject([] { Block b({{Kinds}}, 32); });
  reject([] { Block b({{Load, 4, {0, 1}}}, 32); });
  reject([] { Block b({{Logic, 0, {65536}}}, 32); });
  reject([] { Block b({{Logic}}, 1025); });
  reject([] { Block b({{Load, 4}}, 32); b.lane(0).step(0); });
  reject([] { Block b({{Store, 4}}, 32); b.lane(0).access(0, 1); b.totals(); });
  reject([] { Block b({{Async, 4}}, 32); b.lane(0).access(0, 0); });
  reject([] { Block b({{Branch}}, 32); b.lane(0).step(0); });
  reject([] { Block b({{Branch}}, 32); b.lane(32).branch(0, false); });
  reject([] { Block b({{Float}}, 32); b.lane(0).step(1); });
  reject([] { Block b({{Vote}}, 32); b.lane(0).branch(0, true); });
  reject([] { Grid g({{Integer}}, 0, 32); });
  reject([] { Grid g({{Integer}}, 2, 32); g.write(std::cerr, "bad", 10, 0); });
  reject([] { Grid g({{Integer}}, 2, 32); g.lane(0, 0).step(0); g.lane(1, 0).step(0); g.lane(0, 0); });
  alignas(128) std::uint8_t buf[96]{};
  reject([&] { Reuse r({{"bad", buf, 64}, {"bad", buf + 64, 32}}); });
  reject([&] { Reuse r({{"bad", buf, 64}, {"other", buf + 32, 32}}); });
  reject([&] { Reuse r({{"bad", buf + 1, 32}}); });
  reject([&] { Reuse r({{"bad", buf, 32}}); r.touch(0, 0, false, 0); });
  reject([&] { Reuse r({{"bad\"json", buf, 32}}); });
}
} // namespace

int main() {
  control();
  special();
  independent();
  refuse();
}
