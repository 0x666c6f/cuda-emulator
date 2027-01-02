// SPDX-License-Identifier: Apache-2.0
// Private CPU model for a GB10 kernel with no static shared memory or launch bounds.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <utility>

namespace launch_validation {

enum class Status { success = 0, invalid_value = 1 };

struct Kernel {
  std::size_t dynamic_limit = 49152;

  Status set_dynamic_limit(int bytes) {
    if (bytes < 0 || bytes > 101376) return Status::invalid_value;
    dynamic_limit = static_cast<std::size_t>(bytes);
    return Status::success;
  }

  Status validate(dim3 grid, dim3 block, std::size_t bytes) const {
    if (!grid.x || !grid.y || !grid.z ||
        grid.x > 0x7fffffffu || grid.y > 65535 || grid.z > 65535)
      return Status::invalid_value;
    // Bound each factor before multiplication. Even the largest product fits uint32_t.
    if (!block.x || !block.y || !block.z ||
        block.x > 1024 || block.y > 1024 || block.z > 64 ||
        block.x * block.y * block.z > 1024 || bytes > dynamic_limit)
      return Status::invalid_value;
    return Status::success;
  }
};

// One instance per calling host thread. An immediate error is visible to
// peek/take. Only a submitted operation can contribute a completion error.
class Errors {
  Status last = Status::success;
  Status completion = Status::success;

 public:
  Status record(Status status) {
    if (status != Status::success) last = status;
    return status;
  }

  Status peek() const { return last; }
  Status take() { return std::exchange(last, Status::success); }

  template<class Operation>
  Status submit(Status validation, Operation operation) {
    if (validation != Status::success) return record(validation);
    const auto result = operation();
    if (completion == Status::success) completion = result;
    return Status::success;
  }

  Status synchronize() { return record(std::exchange(completion, Status::success)); }
};

}  // namespace launch_validation
