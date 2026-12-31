// edges.cu on the emulator, with the public headers of an installed one.
//   replay clamp: clamp for the other address modes.   replay less, replay more: another level, if there is one.   replay LINE: the words of that line too.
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

static bool clamp = false;
static int other = 0;
#define MODE_OF(mode) (clamp ? cudaAddressModeClamp : mode)
#define LEVEL_OF(level, levels) (level + other < 0 || level + other >= levels ? level : level + other)
#include "edges.cu"

int main(int argc, char** argv) {
  const char* const what = argc > 1 ? argv[1] : "-1";
  clamp = !strcmp(what, "clamp"), other = !strcmp(what, "less") ? -1 : !strcmp(what, "more");
  return edges(clamp || other ? -1 : atoi(what));
}
