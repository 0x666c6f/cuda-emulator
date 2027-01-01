// multisample.cu on the emulator: tex.2dms and tex.a2dms through emu::read_multisample (the PTX translator does not lower these forms yet), the
// .f16 forms as emu/ptx_texture.h rounds the words, and the launch that stands for <<<>>>. Its lines, or those of a fault:
//   replay sample: every sample gives the texel, not sample 0 alone
//   replay order: tex.a2dms takes {layer, sample, x, y}
//   replay edge: a place outside gives the nearest texel in place of 0
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
static emu::Texel read(const char* shape, unsigned long long t, int4 c) {
  const bool layered = shape[0] == 'a';
  int32_t sample = c.x, layer = layered ? c.y : 0, x = layered ? c.z : c.y, y = layered ? c.w : c.z;
  if (wrong == "order" && layered) std::swap(sample, layer);
  if (wrong == "sample") sample = 0;
  if (wrong == "edge") {
    emu::Texel v = emu::read_multisample(t, sample, layer, x, y);
    for (int32_t dx = -1; dx <= 1 && !v.word[0] && !v.word[1] && !v.word[2] && !v.word[3]; dx++)
      for (int32_t dy = -1; dy <= 1; dy++) {
        v = emu::read_multisample(t, sample, layer, x + dx, y + dy);
        if (v.word[0] || v.word[1] || v.word[2] || v.word[3]) break;
      }
    return v;
  }
  return emu::read_multisample(t, sample, layer, x, y);
}
static unsigned half_of(uint32_t word) {
  float f;
  memcpy(&f, &word, 4);
  const __half h = __float2half_rn(f);
  unsigned short b;
  memcpy(&b, &h, 2);
  return b;
}
static void words(unsigned* o, const emu::Texel& v, bool resident) {
  for (int i = 0; i < 4; i++) o[i] = v.word[i];
  if (resident) o[4] = v.resident;
}
static void halves(unsigned* o, const emu::Texel& v) {
  o[0] = half_of(v.word[0]) | half_of(v.word[1]) << 16, o[1] = half_of(v.word[2]) | half_of(v.word[3]) << 16;
}
#define MS_F32(shape, o, t, c) words(o, read(shape, t, c), false)
#define MS_U32_RESIDENT(shape, o, t, c) words(o, read(shape, t, c), true)
#define MS_F16(shape, o, t, c) halves(o, read(shape, t, c))
#define MS_F16X2(shape, o, t, c) halves(o, read(shape, t, c))
#define MS_S32_OFFSET(shape, o, t, c, offset) words(o, read(shape, t, c), false) // a GB10 does not move by the offset
#define MS_F32_OFFSET_RESIDENT(shape, o, t, c, offset) words(o, read(shape, t, c), true)
#define main fixture_main
#include "multisample.cu"
#undef main

int main(int argc, char** argv) {
  wrong = argc > 1 ? argv[1] : "";
  return fixture_main();
}
