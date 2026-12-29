// SPDX-License-Identifier: Apache-2.0
// What a GB10 does at __brkpt, __prof_trigger and, to compare, __trap. The parent never touches CUDA: each case is a process with a context of its own and a time limit.
// 64 threads each write a mark into host memory, one thread or all make the call, and each writes a second mark.
#include <cuda_runtime.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
enum { NONE = -3, TRAP = -2, BRKPT = -1 };  // else __prof_trigger(which), a constant
template <int W> __global__ void constant(volatile unsigned* out, int who) {
  const unsigned i = threadIdx.x;
  out[i] = 1000u + i;
  if (who < 0 || int(i) == who) {
    if constexpr (W == TRAP) __trap();
    else if constexpr (W == BRKPT) __brkpt();
    else if constexpr (W >= 0) __prof_trigger(W);
  }
  out[64 + i] = 2000u + i;
}
__global__ void variable(volatile unsigned* out, int who, int n) {
  const unsigned i = threadIdx.x;
  out[i] = 1000u + i;
  if (who < 0 || int(i) == who) __prof_trigger(n);
  out[64 + i] = 2000u + i;
}
template <int W> static void launch(int which, unsigned* out, int who) {
  if (which == W) constant<W><<<1, 64>>>(out, who);
  else if constexpr (W < 16) launch<W + 1>(which, out, who);
}
struct Case { char name[40]; int which, who; bool var; int n; };
static const char* s(cudaError_t e) { return cudaGetErrorName(e); }
static int child(const Case& c) {
  unsigned *out, *d;
  cudaError_t e = cudaHostAlloc(&out, 512, cudaHostAllocMapped);
  if (e != cudaSuccess || cudaMalloc(&d, 512) != cudaSuccess) return printf("%s: no setup, %s\n", c.name, s(e)), 9;
  memset(out, 0, 512);
  if (c.var) variable<<<1, 64>>>(out, c.who, c.n);
  else launch<NONE>(c.which, out, c.who);
  const cudaError_t start = cudaGetLastError(), sync = cudaDeviceSynchronize();
  int before = 0, after = 0;
  for (int i = 0; i < 64; ++i) before += out[i] == 1000u + i, after += out[64 + i] == 2000u + i;
  const cudaError_t peek = cudaPeekAtLastError(), get = cudaGetLastError(), again = cudaGetLastError(), sync2 = cudaDeviceSynchronize(), set = cudaMemset(d, 0, 512);
  constant<NONE><<<1, 64>>>(out, 0);
  const cudaError_t next = cudaGetLastError();
  printf("%-26s launch %s | sync %s (%d) | first marks %d, second %d | last error %s, then %s | sync again %s | memset %s | next launch %s\n", c.name, s(start), s(sync), int(sync), before, after, s(get), s(again), s(sync2), s(set), s(next));
  (void)peek;
  fflush(stdout);
  return sync == cudaSuccess ? 0 : 1;
}
int main() {
  Case c[64]; int n = 0;
  auto add = [&](const char* f, int k, int which, int who, bool var, int v) { snprintf(c[n].name, sizeof c[n].name, f, k); c[n].which = which, c[n].who = who, c[n].var = var, c[n].n = v; ++n; };
  add("no call", 0, NONE, -1, false, 0);
  add("__trap, all", 0, TRAP, -1, false, 0); add("__trap, thread 5", 0, TRAP, 5, false, 0);
  add("__brkpt, all", 0, BRKPT, -1, false, 0); add("__brkpt, thread 5", 0, BRKPT, 5, false, 0);
  for (int k = 0; k <= 16; ++k) add("__prof_trigger(%d)", k, k, -1, false, 0);
  add("__prof_trigger(16), no one", 0, 16, 99, false, 0);
  const int v[] = {0, 7, 15, 16, 31, -1, -2147483647 - 1, 2147483647};
  for (int k : v) add("variable %d", k, 0, -1, true, k);
  add("no call, at the end", 0, NONE, -1, false, 0);
  printf("CUDART_VERSION %d, %d cases\n", CUDART_VERSION, n); fflush(stdout);
  for (int k = 0; k < n; ++k) {
    const pid_t p = fork();
    if (!p) _exit(child(c[k]));
    int st = 0, waited = 0;
    while (!waitpid(p, &st, WNOHANG)) {
      if (++waited > 1500) { kill(p, SIGKILL); waitpid(p, &st, 0); printf("%s: stopped after 15 s\n", c[k].name); break; }
      timespec t = {0, 10000000}; nanosleep(&t, nullptr);
    }
    if (WIFSIGNALED(st)) printf("%s: signal %d\n", c[k].name, WTERMSIG(st));
    fflush(stdout);
  }
}
