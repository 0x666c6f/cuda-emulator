// mip_gather.cu on the emulator, with the public headers of an installed one.
//   replay level: from the level after the first one, if there is one.   replay array: from the first level of the array, also through a view.   replay channel: the next channel
//   replay offset: with an offset, which is not there and must stop with its name
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "texture.h"

#include <algorithm>
#include "lines.h"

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
static mip_gather::Line asked(mip_gather::Line l);
#define ASKED(line) asked(line)
#define main capture
#include "mip_gather.cu"
#undef main
static Line asked(Line l) {
  if (wrong == "level" && l.mipmap && std::max(l.first, 0) + 1 < l.levels) l.first = std::max(l.first, 0) + 1, l.last = l.levels - 1;
  if (wrong == "array" && l.first > 0) l.first = 0;
  if (wrong == "channel") l.component = (l.component + 1) % 4;
  return l;
}
static void offset() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaResourceDesc of = {};
  of.resType = cudaResourceTypeMipmappedArray;
  ok(cudaMallocMipmappedArray(&of.res.mipmap.mipmap, &f, make_cudaExtent(8, 8, 0), 2, cudaArrayTextureGather), "cudaMallocMipmappedArray");
  cudaTextureDesc t = {};
  t.normalizedCoords = 1;
  cudaTextureObject_t object = 0;
  ok(cudaCreateTextureObject(&object, &of, &t, 0), "cudaCreateTextureObject");
  emu::TextureRead r;
  r.shape = emu::Shape::Gather, r.at[0] = r.at[1] = 0.5f, r.offset[0] = 1;
  emu::read_texture(object, r);
}
int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  if (wrong == "offset") return offset(), 0;
  return capture();
}
