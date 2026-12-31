// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <cstring>
#include <utility>

namespace {
struct Attribute {
  int id;
  int value;
};

// CUDA 13.5 attribute IDs for the GB10 configuration observed in job 546.
constexpr std::array<Attribute, 4> attributes{{
    {1, 1024}, // Maximum threads per block
    {10, 32},  // Warp size
    {75, 12},  // Compute capability major
    {76, 1},   // Compute capability minor
}};

struct Result {
  int status;
  int value;
};

auto query() {
  std::array<Result, attributes.size()> results{};
  for (std::size_t i = 0; i < attributes.size(); ++i) {
    results[i] = {0, attributes[i].value};
  }
  return results;
}

bool write_results(FILE *trace, const std::array<Result, attributes.size()> &results) {
  if (std::fputs("attribute\tdevice\tstatus\tvalue\n", trace) == EOF) return false;
  for (std::size_t i = 0; i < attributes.size(); ++i) {
    if (std::fprintf(trace, "%d\t0\t%d\t%d\n", attributes[i].id,
                     results[i].status, results[i].value) < 0) return false;
  }
  return std::fflush(trace) == 0;
}
}

int main(int argc, char **argv) {
  const bool swap_values = argc == 3 && std::strcmp(argv[2], "--swap-device-outputs") == 0;
  if (argc != 2 && !swap_values) return 2;

  const auto host = query();
  auto device = query();
  if (swap_values) std::swap(device[0].value, device[1].value);

  FILE *host_trace = std::fopen(argv[1], "w");
  if (!host_trace) return 3;
  const bool host_written = write_results(host_trace, host);
  const int close_status = std::fclose(host_trace);
  if (!host_written || close_status != 0) return 4;
  return write_results(stdout, device) ? 0 : 4;
}
