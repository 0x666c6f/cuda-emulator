// Which gradient reads with maxAnisotropy over 1 the emulator has. Each case is one step away from a read that was compared with a GB10, and
// must stop with the name of what is missing; the reads that were compared must not.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>
#include <string>
#include <vector>

#include "cuda_emu.h"
#include "cuda_builtins.h"

static void ok(cudaError_t e) {
  if (e) printf("error %d\n", int(e)), exit(3);
}
struct Case {
  int width = 64, height = 32, depth = 0, levels = 4, channels = 4, bits = 32;
  bool view = false;
  unsigned flags = 0;
  cudaChannelFormatKind kind = cudaChannelFormatKindFloat;
  cudaTextureDesc t = {};
  float at[2] = {0.4f, 0.6f}, dx[2] = {0.2f, 0}, dy[2] = {0, 0.05f}, dz = 0;
  enum Call { PLANE, PLANES, LINE, CUBE, CUBES } call = PLANE;
  Case() {
    t.normalizedCoords = 1, t.maxAnisotropy = 8, t.maxMipmapLevelClamp = 3, t.filterMode = cudaFilterModeLinear, t.mipmapFilterMode = cudaFilterModeLinear;
    for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
  }
};
static void read(const Case& c) {
  const auto n = [&](int i) { return i < c.channels ? c.bits : 0; };
  const cudaChannelFormatDesc f = {n(0), n(1), n(2), n(3), c.kind};
  cudaResourceDesc r = {};
  r.resType = cudaResourceTypeMipmappedArray;
  ok(cudaMallocMipmappedArray(&r.res.mipmap.mipmap, &f, make_cudaExtent(c.width, c.height, c.depth), c.levels, c.flags));
  cudaTextureObject_t o = 0;
  cudaResourceViewDesc v = {}; // of all levels but the first
  v.format = cudaResViewFormatFloat4, v.width = c.width, v.height = c.height, v.depth = c.depth, v.firstMipmapLevel = 1, v.lastMipmapLevel = c.levels - 1;
  ok(cudaCreateTextureObject(&o, &r, &c.t, c.view ? &v : nullptr));
  const float2 dx = {c.dx[0], c.dx[1]}, dy = {c.dy[0], c.dy[1]};
  const float4 wide = {c.dx[0], c.dx[1], c.dz, 0}, high = {c.dy[0], c.dy[1], 0, 0};
  const bool number = c.t.readMode == cudaReadModeElementType && c.kind != cudaChannelFormatKindFloat;
  if (c.call == Case::PLANE && number) tex2DGrad<uint4>(o, c.at[0], c.at[1], dx, dy);
  else if (c.call == Case::PLANE) tex2DGrad<float4>(o, c.at[0], c.at[1], dx, dy);
  else if (c.call == Case::PLANES) tex2DLayeredGrad<float4>(o, c.at[0], c.at[1], 1, dx, dy);
  else if (c.call == Case::LINE) tex1DGrad<float4>(o, c.at[0], c.dx[0], c.dy[0]);
  else if (c.call == Case::CUBE) texCubemapGrad<float4>(o, c.at[0], c.at[1], 1, wide, high);
  else texCubemapLayeredGrad<float4>(o, c.at[0], c.at[1], 1, 1, wide, high);
}
/* 0: read, 1: stopped with the name, 2: anything else. Each in a process of its own. */
static int outcome(const Case& c) {
  int ends[2];
  fflush(stdout);
  if (pipe(ends)) exit(6);
  const pid_t child = fork();
  if (child < 0) exit(6);
  if (!child) {
    prctl(PR_SET_DUMPABLE, 0); // no core file
    dup2(ends[1], 2);
    read(c);
    _exit(0);
  }
  close(ends[1]);
  std::string said;
  char part[256];
  for (ssize_t n; (n = ::read(ends[0], part, sizeof part)) > 0;) said.append(part, size_t(n));
  close(ends[0]);
  int status = 0;
  waitpid(child, &status, 0);
  if (WIFEXITED(status) && !WEXITSTATUS(status)) return 0;
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && said.find("a gradient read with maxAnisotropy over 1 is not there") != said.npos ? 1 : 2;
}
struct Named {
  const char* name;
  int want;
  std::function<void(Case&)> change;
};
int main() {
  const auto integer = [](Case& c, int bits, cudaChannelFormatKind kind, bool number) { c.bits = bits, c.kind = kind, c.t.readMode = number ? cudaReadModeElementType : cudaReadModeNormalizedFloat; };
  const auto cube = [](Case& c) { c.width = c.height = 32, c.depth = 6, c.flags = cudaArrayCubemap, c.call = Case::CUBE; };
  const std::vector<Named> cases = {
      {"a plane", 0, [](Case&) {}},
      {"layers", 0, [](Case& c) { c.depth = 3, c.flags = cudaArrayLayered, c.call = Case::PLANES; }},
      {"FP16", 0, [](Case& c) { c.bits = 16; }},
      {"normalized bytes", 0, [&](Case& c) { integer(c, 8, cudaChannelFormatKindUnsigned, false); }},
      {"signed normalized shorts", 0, [&](Case& c) { integer(c, 16, cudaChannelFormatKindSigned, false); }},
      {"sRGB", 0, [&](Case& c) { integer(c, 8, cudaChannelFormatKindUnsigned, false), c.t.sRGB = 1; }},
      {"mirror and border", 0, [](Case& c) { c.t.addressMode[0] = cudaAddressModeMirror, c.t.addressMode[1] = cudaAddressModeBorder; }},
      {"a side of 8,192", 0, [](Case& c) { c.width = 8192, c.height = 1, c.levels = 1; }},
      {"no derivative", 0, [](Case& c) { c.dx[0] = c.dy[1] = 0; }},
      {"the smallest normal derivative", 0, [](Case& c) { c.dx[0] = 0x1p-126f; }},
      {"a cube", 0, [&](Case& c) { cube(c); }},
      {"a seamless cube", 0, [&](Case& c) { cube(c), c.t.seamlessCubemap = 1; }},
      {"layers of cubes", 0, [&](Case& c) { cube(c), c.depth = 12, c.flags |= cudaArrayLayered, c.call = Case::CUBES; }},
      {"a cube with a derivative in z", 0, [&](Case& c) { cube(c), c.dz = 0.1f; }},
      {"a cube with one channel", 0, [&](Case& c) { cube(c), c.channels = 1; }},
      {"one channel", 0, [](Case& c) { c.channels = 1; }},
      {"two channels", 0, [](Case& c) { c.channels = 2; }},
      {"a cube with a bias", 0, [&](Case& c) { cube(c), c.t.mipmapLevelBias = 0.5f; }},
      {"a cube with a lowest level", 0, [&](Case& c) { cube(c), c.t.minMipmapLevelClamp = 0.5f; }},
      {"a bias", 0, [](Case& c) { c.t.mipmapLevelBias = 0.5f; }},
      {"a bias that is NaN", 0, [](Case& c) { c.t.mipmapLevelBias = NAN; }},
      {"a lowest level", 0, [](Case& c) { c.t.minMipmapLevelClamp = 0.5f; }},
      {"a highest level", 0, [](Case& c) { c.t.maxMipmapLevelClamp = 2.5f; }},
      {"a highest level that is NaN", 0, [](Case& c) { c.t.maxMipmapLevelClamp = NAN; }},
      {"one channel, one sample", 0, [](Case& c) { c.channels = 1, c.t.maxAnisotropy = 1; }},
      {"a view of the second level", 0, [](Case& c) { c.width = 8192, c.height = 1, c.levels = 2, c.view = true; }},

      {"a view of the second level of a side over 8,192", 1, [](Case& c) { c.width = 8194, c.height = 1, c.levels = 2, c.view = true; }},
      {"a line", 1, [](Case& c) { c.height = 0, c.call = Case::LINE; }},
      {"a line read as a plane", 1, [](Case& c) { c.height = 0; }},
      {"a cube that wraps in x", 1, [&](Case& c) { cube(c), c.t.addressMode[0] = cudaAddressModeWrap; }},
      {"a cube that mirrors in y", 1, [&](Case& c) { cube(c), c.t.addressMode[1] = cudaAddressModeMirror; }},
      {"a cube with a border in z", 1, [&](Case& c) { cube(c), c.t.addressMode[2] = cudaAddressModeBorder; }},
      {"a cube of whole bytes", 1, [&](Case& c) { cube(c), integer(c, 8, cudaChannelFormatKindUnsigned, true), c.t.filterMode = c.t.mipmapFilterMode = cudaFilterModePoint; }},
      {"a cube without normalized coordinates", 1, [&](Case& c) { cube(c), c.t.normalizedCoords = 0; }},
      {"a cube with a derivative in z that is NaN", 1, [&](Case& c) { cube(c), c.dz = NAN; }},
      {"a cube with an infinite derivative in z", 1, [&](Case& c) { cube(c), c.dz = INFINITY; }},
      {"a cube with a subnormal derivative in z", 1, [&](Case& c) { cube(c), c.dz = 0x1p-127f; }},
      {"whole bytes", 1, [&](Case& c) { integer(c, 8, cudaChannelFormatKindUnsigned, true), c.t.filterMode = c.t.mipmapFilterMode = cudaFilterModePoint; }},
      {"whole words", 1, [&](Case& c) { integer(c, 32, cudaChannelFormatKindUnsigned, true), c.t.filterMode = c.t.mipmapFilterMode = cudaFilterModePoint; }},
      {"sRGB of shorts", 1, [&](Case& c) { integer(c, 16, cudaChannelFormatKindUnsigned, false), c.t.sRGB = 1; }},
      {"sRGB of numbers", 1, [](Case& c) { c.t.sRGB = 1; }},
      {"coordinates in texels", 0, [](Case& c) { c.levels = 1, c.t.normalizedCoords = 0; }},
      {"levels without normalized coordinates", 0, [](Case& c) { c.t.normalizedCoords = 0; }},
      {"a view without normalized coordinates", 1, [](Case& c) { c.view = true, c.t.normalizedCoords = 0; }},
      {"a side over 8,192", 1, [](Case& c) { c.width = 8193, c.height = 1, c.levels = 1; }},
      {"a derivative that is NaN", 1, [](Case& c) { c.dx[1] = NAN; }},
      {"a derivative that is infinite", 1, [](Case& c) { c.dy[0] = -INFINITY; }},
      {"a subnormal derivative", 1, [](Case& c) { c.dy[0] = 0x1p-127f; }},
  };
  int wrong = 0;
  for (const Named& n : cases) {
    Case c;
    n.change(c);
    const int got = outcome(c);
    const char* const words[] = {"read", "stopped by name", "failed in another way"};
    if (got != n.want) wrong++, printf("%s: %s, not %s\n", n.name, words[got], words[n.want]);
  }
  if (!wrong) printf("%d reads as they should be\n", int(cases.size()));
  return wrong != 0;
}
