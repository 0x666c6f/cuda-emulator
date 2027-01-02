// accept.cu on the emulator, with the public headers of an installed one.
//   replay normalized: normalizedCoords = 1 for 0.   replay wrap: wrap for clamp, and clamp for wrap
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "runtime_state.h"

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
static std::string wrong;
#define NORMALIZED(n) (wrong == "normalized" && !(n) ? 1 : n)
#define MODE_OF(mode) (wrong == "wrap" && (mode) < 2 ? 1 - (mode) : mode)
#define cudaGetLastError emu::rt::take_last_error // which the public headers do not have
#include "accept.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
