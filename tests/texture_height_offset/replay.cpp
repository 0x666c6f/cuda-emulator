// offset.cu with the public headers of an installed emulator.
//   replay none: no offset.   replay shorter: -2 for all.   replay opposite: the other way.   replay width, replay depth: along that side.
//   replay coordinate: the place moves by as many rows of the smaller level in place of an offset.
//   replay clamp: the row at the edge for all address modes.   replay less, replay more: a level less, and a level more.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <algorithm>
#include <string>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "texture.h"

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
template <class Reads>
static void change(Reads& reads, cudaTextureDesc& t, int height) {
  for (auto& r : reads) {
    int& rows = r.offset[1];
    if (wrong == "none") rows = 0;
    if (wrong == "shorter") rows = std::max(rows, -2);
    if (wrong == "opposite") rows = rows == -8 ? 7 : -rows;
    if (wrong == "width") std::swap(r.offset[0], rows);
    if (wrong == "depth") std::swap(r.offset[2], rows);
    if (wrong == "coordinate") r.at[1] += float(rows) / height, rows = 0;
    r.level += wrong == "less" ? -1 : wrong == "more" ? 1 : 0;
  }
  for (auto& mode : t.addressMode)
    if (wrong == "clamp") mode = cudaAddressModeClamp;
}
#define CHANGE(reads, t, height) change(reads, t, height)
#define main capture
#include "offset.cu"
#undef main

static float texel(cudaTextureObject_t t, const Read& from) {
  emu::TextureRead r;
  r.shape = emu::Shape::D3, r.detail = emu::Detail::Level, r.level = from.level;
  for (int k = 0; k < 3; k++) r.at[k] = from.at[k], r.offset[k] = from.offset[k];
  float value;
  memcpy(&value, emu::read_texture(t, r).word, sizeof value);
  return value;
}

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return capture();
}
