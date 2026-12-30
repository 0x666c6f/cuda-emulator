// SPDX-License-Identifier: Apache-2.0
// The race check and the row instructions of mma_rows.h: a row counts as a load or store of the lane that gives its address, and the wait for the warp orders nothing.
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "cuda_builtins.h"
#include "mma_rows.h"

namespace {
alignas(64) uint8_t region[8192];
volatile uint32_t sink;
#define T threadIdx.x
uint32_t* row(uint32_t lane) { return reinterpret_cast<uint32_t*>(region + 16 * lane); }

void load(const void* p) {
  uint32_t r[4];
  CUDA_EMU_LDMATRIX("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", r, p);
  for (uint32_t x : r) sink = x;
}
void store(void* p) {
  const uint32_t r[2] = {T, 7};
  CUDA_EMU_STMATRIX("stmatrix.sync.aligned.m16n8.x2.trans.shared.b8", p, r);
}

struct Case {
  const char* name;
  const char* error;  // null for a kernel without a race
  void (*kernel)();
};
const Case cases[] = {
    {"a lane's own row", nullptr, [] { for (int i = 0; i < 4; i++) row(T)[i] = T; load(row(T)); }},
    {"another lane's row", "a data race in shared memory", [] { for (int i = 0; i < 4; i++) row(T)[i] = T; load(row(T ^ 1)); }},
    {"another lane's row behind a barrier", nullptr, [] { for (int i = 0; i < 4; i++) row(T)[i] = T; __syncwarp(); load(row(T ^ 1)); }},
    {"one row for all lanes", nullptr, [] { load(row(3)); }},
    {"a write beside the rows", nullptr, [] { if (T == 5) row(32)[0] = 1; load(row(T)); }},
    {"a store, and own row again", nullptr, [] { store(row(T)); if (T < 16) sink = row(T)[2]; }},
    {"a store, and another lane's row", "a data race in shared memory", [] { store(row(T)); if (T == 20) sink = row(4)[2]; }},
    {"a store, and another lane's row behind a barrier", nullptr, [] { store(row(T)); __syncwarp(); if (T == 20) sink = row(4)[2]; }},
    {"two lanes store one row", "a data race in shared memory", [] { store(row(T == 9 ? 8 : T)); }},
    {"the lanes 16 to 31 store no row", nullptr, [] { if (T == 17) row(17)[0] = 1; store(row(T % 16)); }},
};

bool judge(const Case& c, const char* order) {
  int fd[2];
  if (pipe(fd)) return false;
  const pid_t child = fork();
  if (child == 0) {
    dup2(fd[1], 2);
    close(fd[0]), close(fd[1]);
    prctl(PR_SET_DUMPABLE, 0);
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    emu::shared_region(region, sizeof region);
    emu::run_grid({1, 1, 1}, {32, 1, 1}, 2048, c.kernel);
    _exit(0);
  }
  close(fd[1]);
  std::string said;
  char text[1024];
  for (ssize_t n; (n = read(fd[0], text, sizeof text)) > 0;) said.append(text, size_t(n));
  close(fd[0]);
  int status = 0;
  waitpid(child, &status, 0);
  const bool right = c.error ? WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.find(c.error) != std::string::npos : WIFEXITED(status) && WEXITSTATUS(status) == 0;
  if (!right) fprintf(stderr, "WRONG %s, %s: status %d, %s\n", c.name, order, status, said.c_str());
  return right;
}
}  // namespace

int main() {
  int wrong = 0;
  for (const char* order : {"ascending", "descending", "seeded:17"})
    for (const Case& c : cases) wrong += !judge(c, order);
  printf("%zu kernels in 3 orders, %d wrong\n", sizeof cases / sizeof cases[0], wrong);
  return wrong != 0;
}
