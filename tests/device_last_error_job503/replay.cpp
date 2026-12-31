// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <cstring>
#include <optional>
#include <utility>

namespace {
constexpr int success = 0;
constexpr int idle_guard = -99;

struct LastErrorSlot {
  int pending = success;

  int peek() const { return pending; }
  int get() { return std::exchange(pending, success); }
};

using Reads = std::array<int, 5>;

Reads sample(LastErrorSlot &slot) {
  return {slot.peek(), slot.peek(), slot.get(), slot.peek(), slot.get()};
}

struct ChildOutput {
  int runs = 0;
  int marker = idle_guard;
};

struct ParentInvocation {
  LastErrorSlot device_error;
  std::optional<int> child_marker;
  ChildOutput output;

  void complete() {
    if (!child_marker) return;
    ++output.runs;
    output.marker = *std::exchange(child_marker, std::nullopt);
  }
};

struct Scenario {
  const char *label;
  std::optional<int> child_marker;
};

constexpr Scenario scenarios[] = {
    {"idle", std::nullopt},
    {"default-child", 42},
    {"fire-and-forget-child", 73},
};

void write_reads(FILE *out, const Reads &reads) {
  for (const int status : reads) std::fprintf(out, "\t%d", status);
}

bool check_isolation(bool shared_slot) {
  // Synthetic host sentinel. Device errors other than success are unmeasured.
  LastErrorSlot host_error{101};
  ParentInvocation parent;
  auto &device_error = shared_slot ? host_error : parent.device_error;
  return sample(device_error) == Reads{} && host_error.peek() == 101 &&
      host_error.get() == 101 && host_error.peek() == success;
}

void replay(FILE *host_trace) {
  LastErrorSlot host_error;
  std::puts("scenario\tphase\tpeek_1\tpeek_2\tget_1\tpeek_after_get\tget_2");
  std::fputs("scenario\tpeek_1\tpeek_2\tget_1\tpeek_after_get\tget_2\tsynchronize\tcopy\n", host_trace);
  for (const auto &scenario : scenarios) {
    ParentInvocation parent;
    const auto before = sample(parent.device_error);
    parent.child_marker = scenario.child_marker;
    const auto after = sample(parent.device_error);

    const auto host_reads = sample(host_error);
    parent.complete();

    std::printf("%s\tbefore", scenario.label);
    write_reads(stdout, before);
    std::printf("\n%s\tafter", scenario.label);
    write_reads(stdout, after);
    std::printf("\nchild-output\t%s\t%d\t%d\n", scenario.label, parent.output.runs, parent.output.marker);
    std::fprintf(host_trace, "%s", scenario.label);
    write_reads(host_trace, host_reads);
    std::fprintf(host_trace, "\t%d\t%d\n", success, success);
  }
}
}

int main(int argc, char **argv) {
  const bool seed = argc == 2 && std::strcmp(argv[1], "--seed-shared-slot") == 0;
  if (!check_isolation(seed)) {
    std::fputs("host sentinel leaked into device reads\n", stderr);
    return 1;
  }
  if (argc != 2 || seed) return 2;
  FILE *host_trace = std::fopen(argv[1], "w");
  if (!host_trace) return 3;
  replay(host_trace);
  return std::fclose(host_trace) == 0 ? 0 : 4;
}
