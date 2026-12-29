// capture.cu on the emulator: the calls of the runtime that it needs besides textures and arrays, and the launch.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static cudaError_t cudaMalloc(void** p, size_t n) {
  *p = aligned_alloc(256, (n + 255) / 256 * 256);
  return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
static cudaError_t cudaFree(void* p) {
  free(p);
  return cudaSuccess;
}
static cudaError_t cudaMemcpy(void* to, const void* from, size_t n, cudaMemcpyKind) {
  memcpy(to, from, n);
  return cudaSuccess;
}
static cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

static struct Region {
  alignas(64) char bytes[65536 + 4096];
  Region() { emu::shared_region(bytes, sizeof bytes); }
} region;

template <class... A>
struct Launch {
  void (*kernel)(A...);
  int n;
  void operator()(A... a) const {
    emu::run_grid(dim3(uint32_t(n + 255) / 256), dim3(256), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

#ifdef TEXTURE_ANISO
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <string>

#include "fetch.cuh"
/* Whether the read stops the program with its name: it is done in a process of its own. */
static bool rejected(cudaTextureObject_t object, int op, const Query& q) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) exit(6);
  const pid_t child = fork();
  if (child < 0) exit(6);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0); // no core file
    dup2(ends[1], 2);
    fetch<float4>(op, object, q);
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[256];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) said.append(part, (size_t)n);
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.find("a gradient read with maxAnisotropy over 1 is not there") != said.npos;
}
#include "aniso.cu"
#else
#include "capture.cu"
#endif
