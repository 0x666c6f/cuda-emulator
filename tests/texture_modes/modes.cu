// What PTX asks of a texture and C++ cannot: offsets in texels, and whole coordinates. The first 1,200 cases of tests/texture, 384 reads each, in four ways: as
// C++ has it, with an offset, with whole coordinates, and with both. On a GB10 this makes gb10.txt: a digest for each case and way. replay.cpp has it on the emulator.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LAUNCH(call, n) call<<<((n) + 255) / 256, 256>>>
#endif
#define main main_of_the_cpp_test // its textures are used here, and not its program
#include "../texture/capture.cu"
#undef main

enum Way { PLAIN, OFFSET, WHOLE, BOTH, WAYS };
struct Asked { // what a read asks for besides the query
  int offset[3], texel[3], level;
};
/* As the conversion of a GB10: NaN is 0, and what does not fit is the nearest number that does. */
inline int whole_of(double v) { return v != v ? 0 : v >= 2147483647.0 ? 2147483647 : v <= -2147483648.0 ? -2147483647 - 1 : (int)v; }
inline Asked asked_of(const Query& q) {
  return {{q.dx[0] != 0 ? 3 : -2, q.layer % 8, -1}, {whole_of(floor(q.x)), whole_of(floor(q.y)), whole_of(floor(q.z))}, whole_of(q.level)};
}
/* A cubemap has none of these, and linear memory has whole coordinates only, which are those of tex1Dfetch. */
inline bool has(int op, int way) { return way == PLAIN || (op != FETCH1D && !cubes(op) && (op != GATHER || way == OFFSET)); }

#ifdef __CUDACC__
#define OUT "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
#define TEX(name, type, in, more, ...) asm volatile(name ".v4.f32." type " {%0, %1, %2, %3}, [%4, " in "]" more ";" : OUT : "l"(t), __VA_ARGS__)
template <int way>
__device__ void read(int op, unsigned long long t, const Query& q, const Asked& a, float* o) {
  const int ex = a.offset[0], ey = a.offset[1], ez = a.offset[2], ix = a.texel[0], iy = a.texel[1], iz = a.texel[2];
  const float *dx = q.dx, *dy = q.dy;
#define F1 "f"(q.x)
#define I1 "r"(ix)
#define F2 "f"(q.x), "f"(q.y)
#define I2 "r"(ix), "r"(iy)
#define F3 "f"(q.x), "f"(q.y), "f"(q.z)
#define I3 "r"(ix), "r"(iy), "r"(iz)
#define E1 "r"(ex)
#define E2 "r"(ex), "r"(ey)
#define E3 "r"(ex), "r"(ey), "r"(ez)
#define L "r"(q.layer)
/* An instruction by its operands: with FP32 or whole coordinates (C), with an offset or without. */
#define READ(name, in, more, m, FC, IC, OFF)                                  \
  if (way == OFFSET) TEX(name, "f32", in, more ", " m, FC, OFF);              \
  else if (way == WHOLE) TEX(name, "s32", in, more, IC);                      \
  else TEX(name, "s32", in, more ", " m, IC, OFF);                            \
  break
#define ALL(...) __VA_ARGS__
  switch (op) {
    case T1D: READ("tex.1d", "{%5}", "", "{%6}", F1, I1, E1);
    case T1DL: READ("tex.a1d", "{%5, %6}", "", "{%7}", ALL(L, F1), ALL(L, I1), E1);
    case T2D: READ("tex.2d", "{%5, %6}", "", "{%7, %8}", ALL(F2), ALL(I2), ALL(E2));
    case T2DL: READ("tex.a2d", "{%5, %6, %7, %7}", "", "{%8, %9}", ALL(L, F2), ALL(L, I2), ALL(E2));
    case T3D: READ("tex.3d", "{%5, %6, %7, %7}", "", "{%8, %9, %10, %10}", ALL(F3), ALL(I3), ALL(E3));
    case L1D: READ("tex.level.1d", "{%5}", ", %6", "{%7}", ALL(F1, "f"(q.level)), ALL(I1, "r"(a.level)), E1);
    case L1DL: READ("tex.level.a1d", "{%5, %6}", ", %7", "{%8}", ALL(L, F1, "f"(q.level)), ALL(L, I1, "r"(a.level)), E1);
    case L2D: READ("tex.level.2d", "{%5, %6}", ", %7", "{%8, %9}", ALL(F2, "f"(q.level)), ALL(I2, "r"(a.level)), ALL(E2));
    case L2DL: READ("tex.level.a2d", "{%5, %6, %7, %7}", ", %8", "{%9, %10}", ALL(L, F2, "f"(q.level)), ALL(L, I2, "r"(a.level)), ALL(E2));
    case L3D: READ("tex.level.3d", "{%5, %6, %7, %7}", ", %8", "{%9, %10, %11, %11}", ALL(F3, "f"(q.level)), ALL(I3, "r"(a.level)), ALL(E3));
#define D1 "f"(dx[0]), "f"(dy[0])
#define D2 "f"(dx[0]), "f"(dx[1]), "f"(dy[0]), "f"(dy[1])
#define D3 "f"(dx[0]), "f"(dx[1]), "f"(dx[2]), "f"(dy[0]), "f"(dy[1]), "f"(dy[2])
    case G1D: READ("tex.grad.1d", "{%5}", ", {%6}, {%7}", "{%8}", ALL(F1, D1), ALL(I1, D1), E1);
    case G1DL: READ("tex.grad.a1d", "{%5, %6}", ", {%7}, {%8}", "{%9}", ALL(L, F1, D1), ALL(L, I1, D1), E1);
    case G2D: READ("tex.grad.2d", "{%5, %6}", ", {%7, %8}, {%9, %10}", "{%11, %12}", ALL(F2, D2), ALL(I2, D2), ALL(E2));
    case G2DL: READ("tex.grad.a2d", "{%5, %6, %7, %7}", ", {%8, %9}, {%10, %11}", "{%12, %13}", ALL(L, F2, D2), ALL(L, I2, D2), ALL(E2));
    case G3D: READ("tex.grad.3d", "{%5, %6, %7, %7}", ", {%8, %9, %10, %10}, {%11, %12, %13, %13}", "{%14, %15, %16, %16}", ALL(F3, D3), ALL(I3, D3), ALL(E3));
    case GATHER: // the component is a part of the name
      if (way != OFFSET) break;
#define FOUR(c) TEX("tld4." c ".2d", "f32", "{%5, %6}", ", {%7, %8}", F2, E2)
      switch (q.layer & 3) {
        case 0: FOUR("r"); break;
        case 1: FOUR("g"); break;
        case 2: FOUR("b"); break;
        default: FOUR("a");
      }
  }
}
template <int way>
__global__ void read_modes(cudaTextureObject_t t, const Query* q, const Asked* a, float* out, int op, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) read<way>(op, t, q[i], a[i], out + 4 * i);
}
/* The words of a case. */
static std::vector<unsigned> words_of(cudaTextureObject_t t, const Case& c, int way, int) {
  const int n = (int)c.queries.size();
  std::vector<Asked> asked;
  for (const Query& q : c.queries) asked.push_back(asked_of(q));
  static Query* q = 0; // room for the largest case, kept to the end
  static Asked* a = 0;
  static unsigned* out = 0;
  if (!q) ok(cudaMalloc((void**)&q, 65536 * sizeof(Query)), "cudaMalloc", 0), ok(cudaMalloc((void**)&a, 65536 * sizeof(Asked)), "cudaMalloc", 0), ok(cudaMalloc((void**)&out, 65536 * 16), "cudaMalloc", 0);
  if (n > 65536) exit(4);
  ok(cudaMemcpy(q, c.queries.data(), n * sizeof(Query), cudaMemcpyHostToDevice), "cudaMemcpy", 0);
  ok(cudaMemcpy(a, asked.data(), n * sizeof(Asked), cudaMemcpyHostToDevice), "cudaMemcpy", 0);
  if (way == PLAIN) LAUNCH(read_all<float4>, n)(t, q, out, c.op, 0, n);
  else if (way == OFFSET) LAUNCH(read_modes<OFFSET>, n)(t, q, a, (float*)out, c.op, n);
  else if (way == WHOLE) LAUNCH(read_modes<WHOLE>, n)(t, q, a, (float*)out, c.op, n);
  else LAUNCH(read_modes<BOTH>, n)(t, q, a, (float*)out, c.op, n);
  std::vector<unsigned> words(4 * (size_t)n);
  ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize", 0);
  ok(cudaMemcpy(words.data(), out, words.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy", 0);
  return words;
}
#else
static std::vector<unsigned> words_of(cudaTextureObject_t t, const Case& c, int way, int fault);
#endif

/* All digests. The emulator can also ask for something else: see replay.cpp. */
static int modes(int argc, char** argv) {
  const int fault = argc > 1 ? atoi(argv[1]) : 0;
  for (int number = 0; number < 1200; number++) {
    const Case c = make_case(number);
    Object o = make(c, number);
    ok(o.error, "cudaCreateTextureObject", number);
    printf("%d %s", number, kOps[c.op]);
    for (int way = PLAIN; way < WAYS; way++) {
      if (!has(c.op, way)) {
        printf(" -");
        continue;
      }
      const std::vector<unsigned> words = words_of(o.id, c, way, fault);
      printf(" %016llx", digest(words.data(), words.size() * 4));
    }
    printf("\n");
    release(o, number);
  }
  return 0;
}
#ifdef __CUDACC__
int main(int argc, char** argv) { return modes(argc, argv); }
#endif
