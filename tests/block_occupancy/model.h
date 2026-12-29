// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

namespace block_test {

// Only for the empty, four-register kernel in the GB10 probe. Neither
// registers nor static shared memory restrict this kernel's residency.
class Model {
  static constexpr int warp_size = 32;
  static constexpr int warps_per_sm = 1536 / warp_size;
  static constexpr int blocks_per_sm = 24;
  static constexpr int shared_per_sm = 102400;
  static constexpr int reserved_per_block = 1024;
  static constexpr int allocation_unit = 128;
  static constexpr unsigned disable_caching_override = 1;
  int last = 0;

 public:
  int max_threads = 1024;
  std::size_t dynamic_limit = 49152;

  int peek() const { return last; }
  int take() { return std::exchange(last, 0); }

  int basic(int &count, int threads, std::size_t bytes) {
    return with_flags(count, threads, bytes, 0);
  }

  int with_flags(int &count, int threads, std::size_t bytes, unsigned flags) {
    // Invalid requests preserve the caller's storage. Both supported flag
    // values yield the same residency for this kernel on GB10.
    if (threads <= 0 || (flags & ~disable_caching_override)) {
      last = 1;  // cudaErrorInvalidValue
      return last;
    }
    // A valid query can describe a block that cannot be resident. Test
    // these limits before rounding the input to whole warps and bytes.
    if (threads > max_threads || bytes > dynamic_limit) {
      count = 0;
      return 0;
    }
    const int warps = (threads + warp_size - 1) / warp_size;
    const int units = (static_cast<int>(bytes) + allocation_unit - 1) / allocation_unit;
    const int shared = reserved_per_block + units * allocation_unit;
    count = std::min({blocks_per_sm, warps_per_sm / warps, shared_per_sm / shared});
    return 0;
  }
};

}  // namespace block_test
