// gather.cu on the emulator: tld4 through emu::read_texture (the PTX translator does not lower these forms yet), and the launch that stands for
// <<<>>>. Its lines, or those of a fault:
//   replay order: the four texels in the order of the filter, (0, 0), (1, 0), (0, 1), (1, 1), in place of that of tex2Dgather
//   replay layer: the layer is not clamped to the array, as if it wrapped
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include <string>

#include "cuda_builtins.h"
#include "cuda_emu.h"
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
    emu::run_grid(dim3(uint32_t(n + 63) / 64), dim3(64), 0, [&] { kernel(a...); });
  }
};
template <class... A>
Launch<A...> launch(void (*kernel)(A...), int n) { return {kernel, n}; }
#define LAUNCH(call, n) launch(call, n)

static std::string wrong;
static const emu::Shape shape_a2d = emu::Shape::LayeredGather, shape_cube = emu::Shape::CubeGather, shape_acube = emu::Shape::LayeredCubeGather;
template <class R>
static void tld4(uint4* out, unsigned long long t, const R& r, emu::Shape shape, uint32_t component) {
  emu::TextureRead q;
  q.shape = shape, q.component = component, q.layer = r.layer;
  if (wrong == "layer" && shape == emu::Shape::LayeredGather) q.layer = ((r.layer % 3) + 3) % 3;
  if (shape == emu::Shape::LayeredGather) q.at[0] = r.x, q.at[1] = r.y;
  else q.at[0] = r.x, q.at[1] = r.y, q.at[2] = r.z;
  const emu::Texel v = emu::read_texture(t, q);
  *out = wrong == "order" ? make_uint4(v.word[3], v.word[2], v.word[0], v.word[1]) : make_uint4(v.word[0], v.word[1], v.word[2], v.word[3]);
}
#define TLD4(shape, kind, c, out, t, r) tld4(out, t, r, shape_##shape, c)
#define main fixture_main
#include "gather.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
