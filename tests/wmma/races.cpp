// SPDX-License-Identifier: Apache-2.0
// The race check and the matrix loads and stores of mma.h: each lane's elements count as its own accesses, and the wait for the warp orders nothing.
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "cuda_runtime.h"
#include "cuda_builtins.h"
#include "mma.h"
#include "shared_races.h"

namespace {
using namespace nvcuda::wmma;
typedef fragment<accumulator, 16, 16, 16, float> C;
typedef fragment<matrix_a, 16, 16, 16, __half, row_major> A;
typedef fragment<matrix_a, 8, 8, 128, experimental::precision::b1, row_major> Bits;

alignas(64) char shared_memory[8192];
alignas(64) float g[512];
volatile unsigned char sink;
#define T threadIdx.x
// A load whose result nothing uses is none for the compiler.
template <class F, class... Place>
void load(const Place&... place) {
  F f;
  load_matrix_sync(f, place...);
  for (unsigned i = 0; i < sizeof f.x; i++) sink = reinterpret_cast<const unsigned char*>(f.x)[i];
}
float* s() { return reinterpret_cast<float*>(shared_memory); }

struct Case {
  const char* name;
  const char* error;  // null for a kernel without a race
  void (*kernel)();
};
// Element c of row r of a tile of 16 x 16 is of lane 4 (r % 8) + c % 8 / 2.
const Case cases[] = {
    {"two loads", nullptr, [] { load<C>(g, 16u, mem_row_major); load<C>(g, 16u, mem_col_major); }},
    {"a store, and own elements again", nullptr, [] { C c = {}; store_matrix_sync(g, c, 16, mem_row_major); load<C>(g, 16u, mem_row_major); }},
    {"a store, and elements of other lanes", "a data race in global memory", [] { C c = {}; store_matrix_sync(g, c, 16, mem_row_major); load<C>(g, 16u, mem_col_major); }},
    {"the same behind a barrier of the warp", nullptr, [] { C c = {}; store_matrix_sync(g, c, 16, mem_row_major); __syncwarp(); load<C>(g, 16u, mem_col_major); }},
    {"in shared memory", "a data race in shared memory", [] { C c = {}; store_matrix_sync(s(), c, 16, mem_row_major); load<C>(s(), 16u, mem_col_major); }},
    {"in shared memory behind a barrier", nullptr, [] { C c = {}; store_matrix_sync(s(), c, 16, mem_row_major); __syncwarp(); load<C>(s(), 16u, mem_col_major); }},
    {"each lane fills its place first", "a data race in shared memory", [] { for (int i = 0; i < 4; i++) s()[T + 32 * i] = 1; load<A>(reinterpret_cast<const half*>(s()), 16u); }},
    {"and waits", nullptr, [] { for (int i = 0; i < 4; i++) s()[T + 32 * i] = 1; __syncwarp(); load<A>(reinterpret_cast<const half*>(s()), 16u); }},
    {"a write beside the tile", nullptr, [] { if (T == 9) g[20] = 1; load<C>(g, 32u, mem_row_major); }},
    {"a write into the tile by another lane", "a data race in global memory", [] { if (T == 9) g[32] = 1; load<C>(g, 32u, mem_row_major); }},
    {"a write into the tile by the lane that loads it", nullptr, [] { if (T == 4) g[32] = 1; load<C>(g, 32u, mem_row_major); }},
    {"eight of 1,024 bits", "a data race in global memory", [] { if (T == 0) reinterpret_cast<char*>(g)[15] = 1; load<Bits>(reinterpret_cast<const experimental::precision::b1*>(g), 128u); }},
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
    emu::shared_region(shared_memory, sizeof shared_memory);
    emu::register_global_memory(g, sizeof g);
    emu::run_grid({1, 1, 1}, {32, 1, 1}, 2048, c.kernel);
    _exit(emu::shared_accesses_checked() + emu::global_accesses_checked() ? 0 : 3);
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
