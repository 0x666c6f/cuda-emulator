// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <type_traits>

namespace cg = cooperative_groups;
#ifndef WIDTH
#define WIDTH 64
#endif

struct Wide { unsigned long long low, high; };

__global__ void probe(unsigned long long* out, const unsigned long long* input) {
#ifdef EXPLICIT_SCRATCH
  __shared__ cg::block_tile_memory<1024> scratch;
  const auto block = cg::this_thread_block(scratch);
#else
  const auto block = cg::this_thread_block();
#endif

#ifdef DYNAMIC
  out[0] = cg::tiled_partition(block, WIDTH).size();
#elif defined(COALESCED_PARENT)
  out[0] = cg::tiled_partition<WIDTH>(cg::coalesced_threads()).size();
#else
#ifdef NESTED
  auto parent = cg::tiled_partition<128>(block);
  auto tile = cg::tiled_partition<WIDTH>(parent);
  static_assert(std::is_same_v<decltype(tile), cg::thread_block_tile<WIDTH, decltype(parent)>>);
#else
  auto tile = cg::tiled_partition<WIDTH>(block);
  static_assert(std::is_same_v<decltype(tile), cg::thread_block_tile<WIDTH, cg::thread_block>>);
#endif
  const cg::thread_block_tile<WIDTH> erased = tile;
  const auto rank = tile.thread_rank();
  unsigned long long value = erased.meta_group_size() + erased.meta_group_rank() + erased.size() + rank;
#if defined(OPERATIONS)
  const auto word = input[rank];
  tile.sync();
  value += tile.shfl(word, 33) + tile.any(rank == 33) + tile.all(rank < WIDTH);
  value += cg::reduce(tile, word, cg::plus<unsigned long long>());
  value += cg::inclusive_scan(tile, word, cg::plus<unsigned long long>());
  value += cg::exclusive_scan(tile, word, cg::plus<unsigned long long>());
  cg::invoke_one(tile, [] {});
  value += cg::invoke_one_broadcast(tile, [word] { return word; });
  __shared__ unsigned long long buffer[1024];
  cg::memcpy_async(tile, buffer + tile.meta_group_rank() * WIDTH, input, WIDTH * sizeof(word));
  cg::wait_prior<1>(tile);
  cg::wait(tile);
  value += buffer[tile.meta_group_rank() * WIDTH + rank];
#elif defined(BALLOT)
  value += tile.ballot(1);
#elif defined(SHUFFLE_UP)
  value += tile.shfl_up(value, 1);
#elif defined(SHUFFLE_DOWN)
  value += tile.shfl_down(value, 1);
#elif defined(SHUFFLE_XOR)
  value += tile.shfl_xor(value, 1);
#elif defined(MATCH_ALL)
  int pred;
  value += tile.match_all(value, pred);
#elif defined(MATCH)
  value += tile.match_any(value);
#elif defined(WIDE_SHUFFLE)
  value += tile.shfl(Wide{value, 0}, 0).low;
#elif defined(WIDE_REDUCE)
  value += cg::reduce(tile, Wide{value, 0}, [](Wide a, Wide b) { return Wide{a.low + b.low, 0}; }).low;
#elif defined(WIDE_SCAN)
  value += cg::inclusive_scan(tile, Wide{value, 0}, [](Wide a, Wide b) { return Wide{a.low + b.low, 0}; }).low;
#elif defined(WIDE_INVOKE)
  value += cg::invoke_one_broadcast(tile, [value] { return Wide{value, 0}; }).low;
#elif defined(GENERIC)
  const cg::thread_group general = tile;
  value += general.size();
#endif
  out[block.thread_rank()] = value;
#endif
}
