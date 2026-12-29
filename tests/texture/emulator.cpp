// capture.cu, aniso.cu and copies.cu on the emulator: the launch, which stands for <<<>>>.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"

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
#elif defined(TEXTURE_BLEND)
#include "aniso_blend.cu"
#elif defined(TEXTURE_CUBE)
#include "aniso_cube.cu"
#elif defined(TEXTURE_MIXED_CUBE)
#include "aniso_mixed_cube.cu"
#elif defined(TEXTURE_MIXED)
#include "aniso_mixed.cu"
#elif defined(TEXTURE_ZERO)
#include "zero_weight.cu"
#elif defined(TEXTURE_LONG)
#include "long_sides.cu"
#elif defined(TEXTURE_LIMITS)
#include "side_limits.cu"
#elif defined(TEXTURE_LONG_FILTER)
#include "long_filter.cu"
#elif defined(TEXTURE_COPIES)
#include "copies.cu"
#else
#include "capture.cu"
#endif
