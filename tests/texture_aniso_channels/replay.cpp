// channels.cu on the emulator, with the public headers of an installed one.
//   replay 1: one channel for two, and two for one.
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

static bool other_count = false;
#define MADE(channels) (!other_count || channels > 2 ? channels : 3 - channels)
#include "channels.cu"

int main(int argc, char** argv) {
  other_count = argc > 1 && atoi(argv[1]) == 1;
  return channels_read(argc > 2 ? atoi(argv[2]) : -1);
}
