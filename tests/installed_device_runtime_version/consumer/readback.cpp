// SPDX-License-Identifier: Apache-2.0
#include "cuda_runtime_api.h"
#include <cstdio>
#include <cstring>

namespace {
constexpr int success = 0;
constexpr int host_version = 13050;
constexpr int device_version = 6000;
constexpr int initial_values[] = {-1, -2};

bool write_trace(FILE *trace, bool host, int version, bool preserve_output = false) {
  if (std::fputs("initial\tstatus\tvalue\n", trace) == EOF) return false;
  for (const int initial : initial_values) {
    int value = initial;
    int status = success;
    if (host) status = cudaRuntimeGetVersion(&value);
    else if (!preserve_output) value = version;
    if (std::fprintf(trace, "%d\t%d\t%d\n", initial, status, value) < 0) return false;
  }
  return std::fflush(trace) == 0;
}
}

int main(int argc, char **argv) {
  const bool preserve_output = argc == 3 && std::strcmp(argv[2], "--leave-device-output") == 0;
  const bool conflate_versions = argc == 3 && std::strcmp(argv[2], "--use-host-version") == 0;
  if (argc != 2 && !preserve_output && !conflate_versions) return 2;

  FILE *host_trace = std::fopen(argv[1], "w");
  if (!host_trace) return 3;
  const bool host_written = write_trace(host_trace, true, host_version);
  const int close_status = std::fclose(host_trace);
  if (!host_written || close_status != 0) return 4;
  return write_trace(stdout, false, conflate_versions ? host_version : device_version, preserve_output) ? 0 : 4;
}
