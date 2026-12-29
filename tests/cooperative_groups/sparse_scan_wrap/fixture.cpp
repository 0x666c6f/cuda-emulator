// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#include <cstdint>
#include <cstdio>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
using Recorded = std::uint64_t;
constexpr unsigned blocks = 4;
constexpr unsigned lanes = 32;
constexpr Word rank_guard = 0xffffffffu;
constexpr Recorded scan_guard = 0xdeadcafefeedfaceull;

struct Record {
  Word rank, size;
  Recorded inclusive, exclusive;
};
static_assert(sizeof(Record) == 24);

constexpr Word masks[blocks] = {0x80080824u, 0x81420849u, 0x40000002u, 1u << 29};
constexpr Word inputs[blocks][8] = {
  {0xfffffffdu, 2, 1, 0xffffffffu, 2},
  {0x80000000u, 0x80000000u, 0xffffffffu, 1, 0, 7, 0xffffffffu, 9},
  {0xffffffffu, 1},
  {0xffffffffu},
};

template<class T>
void scan(const cg::coalesced_group& group, Word value, Record& row) {
  const T operand = value;
  const T inclusive = cg::inclusive_scan(group, operand, cg::plus<T>{});
  const T exclusive = cg::exclusive_scan(group, operand, cg::plus<T>{});
  row = {group.thread_rank(), group.size(), inclusive, exclusive};
}

void sweep(Record* rows, bool widened) {
  const unsigned block = blockIdx.x;
  const unsigned lane = threadIdx.x;
  if (!(masks[block] & (1u << lane))) return;
  const auto group = cg::coalesced_threads();
  const Word value = inputs[block][group.thread_rank()];
  auto& row = rows[block * lanes + lane];
  if (widened) scan<Recorded>(group, value, row);
  else scan<Word>(group, value, row);
}

int main(int argc, char**) {
  Record rows[blocks * lanes];
  for (auto& row : rows) row = {rank_guard, rank_guard, scan_guard, scan_guard};
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, lanes, 0, [&] { sweep(rows, argc > 1); });
  return std::fwrite(rows, 1, sizeof rows, stdout) == sizeof rows && !std::fflush(stdout) ? 0 : 1;
}
