// modes.cu on the emulator: each read is one call of emu::read_texture. It has the public headers of an installed emulator and no more.
#define CUDA_EMU_ENABLE_TEXTURES
#include <cuda_runtime.h>

#include "cuda_emu.h"
#include "cuda_builtins.h"
#include "texture.h"

struct Nothing {
  template <class... A>
  void operator()(A...) const {}
};
#define LAUNCH(call, n) Nothing{}
#include "modes.cu"

/* What a wrong caller could ask for. check.py wants each to be noticed, but WHOLE_ON_MEMORY: linear memory by whole coordinates is as tex1Dfetch. */
enum Fault { NONE, NEXT_TEXEL, SWAPPED_SIDES, NUMBERS_AS_FP32, NO_OFFSET, OPPOSITE_OFFSET, OFFSET_IN_X_ONLY, OFFSET_IN_THE_COORDINATE, WHOLE_ON_MEMORY, NEXT_ON_MEMORY };

static emu::TextureRead read_of(const Case& c, const Query& q) {
  using emu::Detail;
  using emu::Shape;
  static const Shape shapes[OPS] = {Shape::Fetch, Shape::D1, Shape::D2, Shape::D3, Shape::Layered1, Shape::Layered2, Shape::Gather, Shape::D1, Shape::D2, Shape::D3, Shape::Layered1, Shape::Layered2,
                                    Shape::D1, Shape::D2, Shape::Layered1, Shape::Layered2, Shape::Cube, Shape::LayeredCube, Shape::Cube, Shape::LayeredCube, Shape::D3, Shape::Cube, Shape::LayeredCube};
  const int op = c.op, dims = cubes(op) ? 3 : dimensions(op);
  emu::TextureRead r;
  r.shape = shapes[op];
  r.detail = (op >= L1D && op <= L2DL) || op == LCUBE || op == LCUBEL ? Detail::Level : (op >= G1D && op <= G2DL) || op >= G3D ? Detail::Gradient : Detail::Base;
  r.at[0] = q.x, r.at[1] = q.y, r.at[2] = q.z, r.level = q.level;
  r.layer = op == GATHER ? q.layer & 3 : q.layer;
  for (int i = 0; i < dims; i++) r.dx[i] = q.dx[i], r.dy[i] = q.dy[i];
  return r;
}
static std::vector<unsigned> words_of(cudaTextureObject_t t, const Case& c, int way, int fault) {
  std::vector<unsigned> words;
  const int dims = cubes(c.op) ? 3 : dimensions(c.op);
  for (const Query& q : c.queries) {
    const Asked a = asked_of(q);
    emu::TextureRead r = read_of(c, q);
    if (c.op == FETCH1D && (fault == WHOLE_ON_MEMORY || fault == NEXT_ON_MEMORY)) {
      r.shape = emu::Shape::D1, r.whole = true, r.texel[0] = fault == NEXT_ON_MEMORY ? (int)((unsigned)r.layer + 1) : r.layer;
      r.layer = 0;
    }
    if (way == WHOLE || way == BOTH) {
      r.whole = true, r.level = (float)a.level;
      for (int i = 0; i < dims; i++) r.texel[i] = a.texel[i];
      if (fault == NEXT_TEXEL) r.texel[0] = (int)((unsigned)r.texel[0] + 1);
      if (fault == SWAPPED_SIDES && dims > 1) std::swap(r.texel[0], r.texel[1]);
      if (fault == NUMBERS_AS_FP32) {
        r.whole = false;
        for (int i = 0; i < dims; i++) r.at[i] = (float)a.texel[i];
      }
    }
    if (way == OFFSET || way == BOTH) {
      for (int i = 0; i < dims; i++) r.offset[i] = a.offset[i];
      if (fault == NO_OFFSET) memset(r.offset, 0, sizeof r.offset);
      if (fault == OPPOSITE_OFFSET)
        for (int& o : r.offset) o = -o;
      if (fault == OFFSET_IN_X_ONLY) r.offset[1] = r.offset[2] = 0;
      if (fault == OFFSET_IN_THE_COORDINATE) { // the coordinate moves by as much of the first level, in FP32
        const int side[3] = {c.w, c.h, c.d};
        const bool share = c.normalized || c.levels > 1;
        for (int i = 0; i < dims; i++) r.at[i] += share ? (float)r.offset[i] / (float)side[i] : (float)r.offset[i], r.offset[i] = 0;
      }
    }
    const emu::Texel got = emu::read_texture(t, r);
    words.insert(words.end(), got.word, got.word + 4);
  }
  return words;
}

/* replay limit SIDE OFFSET: a volume of 16x16x16 texels, each with its own number, is read at the texel 8, 8, 8 with an offset along one side. The number is printed. */
static int limit(int side, int offset) {
  const int n = 16;
  const cudaChannelFormatDesc f = cudaCreateChannelDesc<float>();
  std::vector<float> texels(n * n * n);
  for (size_t i = 0; i < texels.size(); i++) texels[i] = (float)i;
  cudaMemcpy3DParms p = {};
  ok(cudaMalloc3DArray(&p.dstArray, &f, make_cudaExtent(n, n, n), 0), "cudaMalloc3DArray", 0);
  p.srcPtr = make_cudaPitchedPtr(texels.data(), n * sizeof(float), n, n), p.extent = make_cudaExtent(n, n, n), p.kind = cudaMemcpyHostToDevice;
  ok(cudaMemcpy3D(&p), "cudaMemcpy3D", 0);
  cudaResourceDesc d = {};
  d.resType = cudaResourceTypeArray, d.res.array.array = p.dstArray;
  cudaTextureDesc t = {};
  for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
  cudaTextureObject_t o = 0;
  ok(cudaCreateTextureObject(&o, &d, &t, 0), "cudaCreateTextureObject", 0);
  emu::TextureRead r;
  r.shape = emu::Shape::D3;
  r.at[0] = r.at[1] = r.at[2] = n / 2 + 0.5f;
  r.offset[side] = offset;
  float value;
  memcpy(&value, emu::read_texture(o, r).word, sizeof value);
  printf("%g\n", value);
  return 0;
}

/* replay [FAULT], or replay stop NUMBER: a read that is not there and must stop with its name. */
int main(int argc, char** argv) {
  if (argc == 4) return limit(atoi(argv[2]), atoi(argv[3]));
  if (argc < 3) return modes(argc, argv);
  const int number = atoi(argv[2]);
  const bool cube = number == 0 || number == 1, gather = number == 2, memory = number == 3;
  cudaResourceDesc d = {};
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
  if (memory) {
    d.resType = cudaResourceTypeLinear, d.res.linear.desc = f, d.res.linear.sizeInBytes = 256;
    ok(cudaMalloc(&d.res.linear.devPtr, 256), "cudaMalloc", 0);
  } else {
    d.resType = cudaResourceTypeArray;
    ok(cudaMalloc3DArray(&d.res.array.array, &f, make_cudaExtent(8, 8, cube ? 6 : 0), cube ? cudaArrayCubemap : gather ? cudaArrayTextureGather : 0), "cudaMalloc3DArray", 0);
  }
  cudaTextureDesc t = {};
  t.normalizedCoords = !memory, t.maxAnisotropy = number == 6 ? 4 : 0;
  for (auto& mode : t.addressMode) mode = cudaAddressModeClamp;
  cudaTextureObject_t o = 0;
  cudaResourceViewDesc view = {};
  view.format = cudaResViewFormatFloat4, view.width = view.height = 8;
  ok(cudaCreateTextureObject(&o, &d, &t, number >= 7 ? &view : 0), "cudaCreateTextureObject", 0);
  emu::TextureRead r;
  r.shape = cube ? emu::Shape::Cube : gather ? emu::Shape::Gather : memory ? emu::Shape::Fetch : emu::Shape::D2;
  r.at[0] = r.at[1] = r.at[2] = 0.5f;
  if (number == 6) r.detail = emu::Detail::Gradient, r.dx[0] = r.dy[1] = 0.25f;
  if (number == 0 || number == 2 || number == 8) r.whole = true;
  else r.offset[number == 5] = number == 4 ? 8 : number == 5 ? -9 : 1;
  emu::read_texture(o, r);
  return 0;
}
