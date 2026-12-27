/* CLI/shadow: synthetic CPU capture only. No CLI route, device or parity claim.
 *
 * Independent expectation for a future reader, in capture order (hex bytes):
 *   ordinal 0, block 0: 21 24 27 2a
 *   ordinal 1, block 1: 31 34 37 3a
 * Require exactly these two rows from one launch. Negative control: in a copy
 * of the capture flip bit 0 of row 1 byte 3 (3a -> 3b). Reject at that byte
 * even though row 0, the order and all other bytes still match.
 */
#include <cstdint>
#include <cstdio>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned kRows = 2, kBytes = 4;
alignas(128) thread_local std::uint8_t guard[4096];

struct Row {
  unsigned block;
  std::uint8_t bytes[kBytes];
};
}  // namespace

int main() {
  Row capture[kRows] = {};
  unsigned count = 0;
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  emu::run_grid(kRows, 32, 0, [&] {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    // This CPU emulator runs one block at a time. Append on entry, never
    // sort by block index. All lanes see the same slot after the barrier.
    if (lane == 0) {
      if (count >= kRows) emu::stop("extra synthetic row");
      capture[count++].block = row;
    }
    __syncthreads();
    if (lane < kBytes) {
      capture[count - 1].bytes[lane] =
          static_cast<std::uint8_t>(0x21u + 16u * row + 3u * lane);
    }
  });

  if (count != kRows) return 1;
  for (unsigned i = 0; i < count; ++i) {
    const Row& row = capture[i];
    if (std::printf("{\"origin\":\"synthetic\",\"ordinal\":%u,\"block\":%u,\"bytes_hex\":\"",
                    i, row.block) < 0) return 2;
    for (auto byte : row.bytes)
      if (std::printf("%02x", static_cast<unsigned>(byte)) < 0) return 2;
    if (std::puts("\"}") < 0) return 2;
  }
  return std::fflush(stdout) == 0 ? 0 : 2;
}
