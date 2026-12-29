/* bulk.h — bulk copies and the transactions of an mbarrier, as the scheduler has them. ptx_bulk.h has the instructions.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Outside API 1. docs/PTX_BULK.md has the rules. */
#ifndef CUDA_EMU_BULK_H
#define CUDA_EMU_BULK_H

#include <functional>
#include <vector>

#include "cuda_emu.h"

namespace emu::bulk {

/* mbarrier.arrive and arrive_drop with a count and .expect_tx, also at a barrier of another block of the cluster. The state is the one before, as on a GB10. */
uint64_t arrive(uint64_t* word, uint32_t count, uint32_t expect, bool drop);
/* mbarrier.expect_tx (more) and complete_tx (fewer): the bytes that a phase still waits for. Also at another block. */
void transact(uint64_t* word, uint32_t bytes, bool more);

/* Of a shared::cluster address of 32 bits, or of shared::cta with `own`: the bytes it stands for here. `what` is the message if there are none. */
uint8_t* window(uint32_t address, size_t bytes, bool own, const char* what);
/* The same place in the block of this rank. */
uint8_t* at_rank(uint8_t* p, uint32_t rank);

/* What cluster.h has, for statements of PTX, whose source need not ask for its names. */
struct Place {
  bool given;
  dim3 dims, grid;
  uint3 index, block;
  uint32_t rank, size;
};
Place here();
void cluster_arrive(bool relaxed);
void cluster_wait();
void cluster_fence();

/* exit: the running lane ends here, however deep in the calls of its kernel. */
[[noreturn]] void exit_lane();

/* The next cluster of the launch that has not started never does, and `first` is the index of its first block. False if there is none. */
bool cancel_cluster(uint3& first);

/* Where a block's shared memory has this byte. */
uint32_t offset_of(const uint8_t* p);

struct Piece {
  uint32_t at, bytes;
};
/* A copy into shared memory that tells the barrier `word` in the same block of each byte that has come. It comes when a lane waits at that barrier, in one piece or in
 * two, and at the latest when the block that started it or the one that gets it ends. bring(from, to) has bytes from … to − 1 come. */
struct Incoming {
  uint64_t* word;
  uint8_t* to;
  const void* from;  // for the race check. Null if the values are in registers
  uint32_t bytes, unit;
  bool replaces;  // what is there is lost at once. Not so for a reduction
  std::function<void(uint32_t, uint32_t)> bring;
  std::vector<Piece> pieces = {};  // the places behind `to` that the bytes get, if these are not the next ones in the same order
};
void start(Incoming copy);

/* A copy from the block's shared memory to global memory, in the bulk group that the lane has open. The source is read at the wait for its group, also at wait_group.read,
 * and the destination is written at the wait for all of it or when the lane ends. */
void start_out(const uint8_t* from, uint32_t bytes, std::function<void(const uint8_t*)> write);
void commit();
void wait(uint32_t groups, bool read);

}  // namespace emu::bulk
#endif
