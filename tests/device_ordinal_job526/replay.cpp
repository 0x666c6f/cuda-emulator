// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstring>
#include <utility>

namespace {
constexpr int success = 0;

// The captured configuration has one visible device with ordinal zero selected.
struct SingleDevice {
  int get_device(int &ordinal) const {
    ordinal = 0;
    return success;
  }

  int get_device_count(int &count) const {
    count = 1;
    return success;
  }
};

struct QueryResults {
  int ordinal_status;
  int ordinal;
  int count_status;
  int count;
};

QueryResults query(const SingleDevice &scope) {
  int ordinal = -99;
  int count = -77;
  const int ordinal_status = scope.get_device(ordinal);
  const int count_status = scope.get_device_count(count);
  return {ordinal_status, ordinal, count_status, count};
}

bool write_results(FILE *trace, const QueryResults &result) {
  return std::fprintf(trace, "api\tstatus\tvalue\ncudaGetDevice\t%d\t%d\ncudaGetDeviceCount\t%d\t%d\n",
                      result.ordinal_status, result.ordinal, result.count_status, result.count) >= 0;
}
}

int main(int argc, char **argv) {
  const bool swap_values = argc == 3 && std::strcmp(argv[2], "--swap-device-outputs") == 0;
  if (argc != 2 && !swap_values) return 2;

  const SingleDevice host_scope, device_scope;
  const auto host = query(host_scope);
  auto device = query(device_scope);
  if (swap_values) std::swap(device.ordinal, device.count);

  FILE *host_trace = std::fopen(argv[1], "w");
  if (!host_trace) return 3;
  const bool host_written = write_results(host_trace, host);
  const int close_status = std::fclose(host_trace);
  if (!host_written || close_status != 0) return 4;
  return write_results(stdout, device) ? 0 : 4;
}
