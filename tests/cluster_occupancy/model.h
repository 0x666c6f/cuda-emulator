// SPDX-License-Identifier: Apache-2.0
// Isolated GB10 model for the two empty, four-register kernels in probe.cpp.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cluster_test {

enum class Status { success = 0, invalid_value = 1, invalid_cluster = 912 };
enum class Attribute { required_width = 11, nonportable = 14 };

struct Kernel {
  const int required_width;  // 0 for an unconstrained kernel
  bool nonportable = false;

  Status set(Attribute id, int value) {
    if (id == Attribute::required_width && required_width) return Status::invalid_value;
    if (id != Attribute::nonportable || (value != 0 && value != 1))
      throw std::invalid_argument("unsupported kernel attribute in cluster probe");
    nonportable = value != 0;
    return Status::success;
  }
};

// The probe is one-dimensional. -1 omits the corresponding launch attribute.
// Mode -2 supplies the default scheduling preference (5), 0..2 supply attribute 17.
struct Config {
  int width, mode, threads, grid, shared;
};

class Validator {
  static constexpr int portable_width = 8;
  static constexpr int max_width = 12;
  static constexpr int shared_limit = 49152;
  const int placement_limit;

  static int width(const Kernel &k, const Config &c) {
    return c.width < 0 ? k.required_width : c.width;
  }

  static Status validate(const Kernel &k, const Config &c) {
    if (c.mode < -2 || c.mode > 2 || c.width < -1 || c.width > 16 ||
        c.threads < 1 || c.threads > 1024 || c.grid < 1 || c.shared < 0)
      throw std::invalid_argument("outside the cluster probe's input domain");
    // On the captured driver even explicitly requesting default mode fails.
    if (c.mode >= 0) return Status::invalid_value;
    const int w = width(k, c);
    if (c.width == 0 || (k.required_width && w != k.required_width) ||
        (w && c.grid % w) || (!k.nonportable && w > portable_width))
      return Status::invalid_cluster;
    return Status::success;
  }

 public:
  explicit Validator(int placement = max_width) : placement_limit(placement) {}

  Status potential(const Kernel &k, const Config &c, int &out) const {
    const auto status = validate(k, c);
    if (status != Status::success) return status;
    out = c.shared > shared_limit ? 0 : (k.nonportable ? max_width : portable_width);
    return Status::success;
  }

  Status active(const Kernel &k, const Config &c, int &out) const {
    const auto status = validate(k, c);
    if (status != Status::success) return status;
    const int w = width(k, c);
    if (!w || w > placement_limit || c.shared > shared_limit) {
      out = 0;
      return Status::success;
    }
    // Fit to the GB10 capture: four groups of 12 SMs, at most two
    // resident blocks per SM, and only whole clusters within each group.
    const int blocks_per_sm = std::min(2, 1536 / c.threads);
    out = 4 * ((12 * blocks_per_sm) / w);
    return Status::success;
  }

  Status launch(const Kernel &k, const Config &c) const {
    const auto status = validate(k, c);
    if (status != Status::success) return status;
    if (width(k, c) > placement_limit) return Status::invalid_cluster;
    if (c.shared > shared_limit) return Status::invalid_value;
    return Status::success;
  }
};

// Rejections affect the last error immediately, never the completion status.
class Caller {
  Status last = Status::success;
  Status completion = Status::success;

 public:
  Status record(Status status) {
    if (status != Status::success) last = status;
    return status;
  }
  Status take() { return std::exchange(last, Status::success); }

  template<class Operation>
  Status submit(Status status, Operation operation) {
    if (status != Status::success) return record(status);
    const auto result = operation();
    if (completion == Status::success) completion = result;
    return Status::success;
  }
  Status synchronize() { return record(std::exchange(completion, Status::success)); }
};

}  // namespace cluster_test
