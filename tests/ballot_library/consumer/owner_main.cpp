// SPDX-License-Identifier: Apache-2.0
// Whose p1::emu_rounding is it? The program defines it, and here its library does too. With shown names the two are one variable. With hidden names, or with
// -Bsymbolic, each side has its own, and its lanes ask for the rounding that it says.
//
//   owner 1   the two are one variable
//   owner 2   they are two
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>

#include "api.h"
#include "cuda_builtins.h"
#include "scaled_words.h"

namespace {
alignas(128) uint8_t region[4096];
const uint32_t kOfLibrary[3] = {0, 0xFFFFFFFF, 0xAAAAAAAA};
const char* const kSide[3] = {"all in the program", "all in the library", "odd lanes in the library"};
uint32_t side_now;
int roundings[2];  // of the program, and then of the library
float got[32][4];
constexpr scaled::Case kCase = {true, 9, 0, 0, true};
void product() {
  Fragments f = fragments(kCase, threadIdx.x);
  (kOfLibrary[side_now] >> threadIdx.x) & 1 ? library_mxfp4(kCase.selector, f) : program_mxfp4(kCase.selector, f);
  memcpy(got[threadIdx.x], f.c, 16);
}
// How many words are those of each rounding.
void judge() {
  *program_rounding() = roundings[0];
  *library_rounding() = roundings[1];
  emu::run_grid(1, 32, 0, product);
  uint32_t as[2] = {}, both = 0;
  for (uint32_t t = 0; t < 32; ++t)
    for (uint32_t r = 0; r < 4; ++r) {
      const float zero = expected(kCase, t / 4 + 8 * (r / 2), 2 * (t % 4) + r % 2, 0), one = expected(kCase, t / 4 + 8 * (r / 2), 2 * (t % 4) + r % 2, 1);
      const bool is_zero = !memcmp(&got[t][r], &zero, 4), is_one = !memcmp(&got[t][r], &one, 4);
      as[0] += is_zero, as[1] += is_one, both += is_zero && is_one;
    }
  fprintf(stderr, "rounding %s\n", both == 128 ? "does not matter" : as[0] == 128 ? "0" : as[1] == 128 ? "1" : "of neither");
}

uint32_t cases = 0, wrong = 0;
void expect(const std::string& name, const char* order, const std::function<void()>& body, const std::string& want, int want_end) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) abort();
  const pid_t pid = fork();
  if (pid < 0) abort();
  if (pid == 0) {
    dup2(ends[1], STDERR_FILENO);
    close(ends[0]);
    close(ends[1]);
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    prctl(PR_SET_DUMPABLE, 0);
    alarm(20);
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    unsetenv("CUDA_EMU_BLOCK_ORDER");
    emu::shared_region(region, sizeof region);
    body();
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[512];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) abort();
  const int end = WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
  for (size_t at; (at = said.find(" (code 0x")) != std::string::npos;) said.erase(at, said.find(')', at) + 1 - at);
  cases++;
  if (said == want && end == want_end) return;
  wrong++;
  fprintf(stderr, "%s, %s: ends with %d, not %d\n got  %s\n want %s\n", name.c_str(), order, end, want_end, said.c_str(), want.c_str());
}
void stops(const std::string& name, const std::function<void()>& body, const std::string& says) { expect(name, "ascending", body, "cuda_emu: " + says, -SIGABRT); }
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2) return 2;
  const bool two = !strcmp(argv[1], "2");
  expect("the variable", "ascending", [] { fputs(program_rounding() == library_rounding() ? "one\n" : "two\n", stderr); }, two ? "two\n" : "one\n", 0);
  for (const int program : {0, 1})
    for (const int library : {0, 1})
      for (uint32_t side = 0; side < 3; ++side) {
        roundings[0] = program, roundings[1] = library, side_now = side;
        const std::string name = std::string(kSide[side]) + ", rounding " + std::to_string(program) + " in the program and " + std::to_string(library) + " in the library";
        if (two && side == 2 && program != library)
          stops(name, judge, "the lanes of an MXFP4 mma disagree on the rounding (block 0.0.0, thread 31, warp 0, lane 31)\n");
        else
          expect(name, "ascending", judge, "rounding " + std::to_string(two && side == 0 ? program : library) + "\n", 0);
      }
  printf("%u cases, %u not as declared\n", cases, wrong);
  return wrong != 0;
}
