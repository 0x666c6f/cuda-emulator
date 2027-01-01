// fetch_types.cu on the emulator, with the public headers of an installed one.
//   replay clamp: a place outside the texels reads the nearest one, not zeros
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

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
static std::string wrong;
#define FETCH_AT(x, width) (wrong == "clamp" ? ((x) < 0 ? 0 : (x) >= (width) ? (width) - 1 : (x)) : (x))
#include "fetch_types.cu"

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture(argc > 2 ? atoi(argv[2]) : -1);
}
