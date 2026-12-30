// SPDX-License-Identifier: Apache-2.0
// Tiles that cp.async brings into shared memory, ldmatrix into registers and a matrix product uses, step after step in a ring, as kernels have it. The same source runs on a
// GB10 with nvcc (README.md) and through tools/inline_ptx.py. Two warps fill the tiles of both. Writes the registers and, by stmatrix, the shared memory of each block.
//   pipeline OUT          every kernel: how the bytes come (COPY), how many groups stay in flight (AHEAD), what uses them (PRODUCT)
//   pipeline OUT early    the emulator alone: waits for one group too few, which must show
// With FAULTS, for the emulator alone, also OUT.0, OUT.1 and so on: every kernel with that fault.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define TILES __shared__ __align__(16) unsigned char tiles[kStages * kStage + kStage];
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
alignas(64) static unsigned char tiles[1 << 14];
#define TILES
#ifdef FAULTS  // check.py puts this many faults into the statements below, each as `if (fault(i))` beside the right one
#include <array>
#include <string>
#include <vector>
static int wrong = -1;
static bool reached[FAULTS];
static bool fault(int i) { return __atomic_store_n(&reached[i], true, __ATOMIC_RELAXED), wrong == i; }
#endif
#endif

typedef uint32_t U;
constexpr U kStages = 3, kStage = 2048, kSteps = 7, kBlocks = 64, kThreads = 64;  // a stage: for each warp 512 bytes of A, then 512 of B
struct Out {
  U d[kThreads][8];
  U stored[kStage / 4];
};

__device__ inline U at(const void* p) { return (U)__cvta_generic_to_shared(p); }

template <int COPY>
__device__ inline void bring(unsigned char* to, const unsigned char* from) {
  constexpr U width = COPY == 0 ? 4 : COPY == 1 ? 8 : 16;
  for (U o = threadIdx.x * width; o < kStage; o += kThreads * width) {
    if (COPY == 0) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(at(to + o)), "l"(from + o) : "memory");
    if (COPY == 1) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"(at(to + o)), "l"(from + o) : "memory");
    if (COPY == 2) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "r"(at(to + o)), "l"(from + o) : "memory");
    if (COPY == 3) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(at(to + o)), "l"(from + o) : "memory");
    // The first 0, 4, 8, 12 or 16 bytes, and zeros behind them
    if (COPY == 4) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(at(to + o)), "l"(from + o), "r"(o / 16 % 5 * 4) : "memory");
  }
  asm volatile("cp.async.commit_group;" : : : "memory");
}

#define FOUR(X) "=f"(X[0]), "=f"(X[1]), "=f"(X[2]), "=f"(X[3])
#define GIVEN(X) "f"(X[0]), "f"(X[1]), "f"(X[2]), "f"(X[3])
#define WORDS(X) "=r"(X[0]), "=r"(X[1]), "=r"(X[2]), "=r"(X[3])
#define HELD(X) "r"(X[0]), "r"(X[1]), "r"(X[2]), "r"(X[3])

// d is the accumulator, eight words of a lane, in the types of the product.
template <int PRODUCT>
__device__ inline void use(const unsigned char* tile, U step, U* d) {
  const U lane = threadIdx.x % 32, mine = threadIdx.x / 32 * 1024;
  const unsigned char *A = tile + mine, *B = A + 512;
  U a[4], b[4];
  const unsigned char* row = A + (lane % 16) * 32 + lane / 16 * 16;  // 16 rows of 32 bytes in four matrices
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : WORDS(a) : "r"(at(row)) : "memory");
  row = B + lane * 16;
  if (PRODUCT <= 1) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : WORDS(b) : "r"(at(row)) : "memory");
  if (PRODUCT == 2) asm volatile("ldmatrix.sync.aligned.trans.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];" : WORDS(b) : "r"(at(row)) : "memory");
  if (PRODUCT == 3 || PRODUCT == 6) asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];" : WORDS(b) : "r"(at(row)) : "memory");
  if (PRODUCT == 4) {
    // Lanes 16 to 31 give no row, and what they have as address does not count
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(lane < 16 ? at(row) : 3u) : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2+256];" : "=r"(b[2]), "=r"(b[3]) : "r"(lane < 16 ? at(row) : 3u) : "memory");
  }
  if (PRODUCT == 5) asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 {%0,%1,%2,%3}, [%4];" : WORDS(b) : "r"(at(row)) : "memory");
  if (PRODUCT == 7)
    for (U i = 0; i < 4; i++)
      asm volatile("ldmatrix.sync.aligned.m8n8.x1.b16 {%0}, [%1];" : "=r"(b[i]) : "l"(B + 128 * i + lane % 8 * 16) : "memory");

  float f[8];
  memcpy(f, d, sizeof f);
  float *g = f + 4;
  U* e = d + 4;
  if (PRODUCT == 0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : FOUR(f) : HELD(a), "r"(b[0]), "r"(b[1]), GIVEN(f));
    // The same registers as plain 32-bit ones
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : WORDS(e) : HELD(a), "r"(b[2]), "r"(b[3]), HELD(e));
    memcpy(g, e, 16);
  }
  if (PRODUCT == 1) {
    asm volatile("mma.sync.aligned.row.col.m16n8k16.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : FOUR(f) : HELD(a), "r"(b[0]), "r"(b[1]), GIVEN(f));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};" : FOUR(g) : "r"(a[0]), "r"(a[1]), "r"(b[2]), GIVEN(g));
  }
  if (PRODUCT == 2) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : FOUR(f) : HELD(a), "r"(b[0]), "r"(b[1]), GIVEN(f));
    asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};" : FOUR(g) : "r"(a[2]), "r"(a[3]), "r"(b[3]), GIVEN(g));
  }
  if (PRODUCT == 4) {
    const U pairs[6] = {4, 8, 12, 9, 13, 14};  // two of four places, in ascending order
    U metadata = 0;
    for (U i = 0; i < 8; i++) metadata |= pairs[(lane * 7 + i * 5 + step) % 6] << 4 * i;
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0;"
                 : FOUR(f) : HELD(a), HELD(b), GIVEN(f), "r"(metadata));
    asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1;"
                 : FOUR(g) : HELD(a), HELD(b), GIVEN(g), "r"(metadata));
  }
  if (PRODUCT == 5) {
    const U scale_a = 0x7F80817Eu + lane * 0x01010101u, scale_b = 0x82807E7Fu;
    const unsigned short byte = (unsigned short)(step % 4), thread = (unsigned short)(step % 2);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%16,%17}, %15, {2,1};"
                 : FOUR(f) : HELD(a), "r"(b[0]), "r"(b[1]), GIVEN(f), "r"(scale_a), "r"(scale_b), "h"(byte), "h"(thread));
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e5m2.e2m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : FOUR(g) : HELD(a), "r"(b[2]), "r"(b[3]), GIVEN(g));
  }
  if (PRODUCT == 0 || PRODUCT == 1 || PRODUCT == 2 || PRODUCT == 4 || PRODUCT == 5) memcpy(d, f, sizeof f);
  if (PRODUCT == 3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : WORDS(d) : HELD(a), "r"(b[0]), "r"(b[1]), HELD(d));
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : WORDS(e) : HELD(a), "r"(b[2]), "r"(b[3]), HELD(e));
  }
  if (PRODUCT == 6) {
    double x[2], y[4];
    memcpy(x, a, 8), memcpy(x + 1, b, 8), memcpy(y, d, 32);
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64.rm {%0,%1}, {%2}, {%3}, {%4,%5};" : "=d"(y[0]), "=d"(y[1]) : "d"(x[0]), "d"(x[1]), "d"(y[0]), "d"(y[1]));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%4,%5};" : "=d"(y[2]), "=d"(y[3]) : "d"(x[1]), "d"(x[0]), "d"(y[2]), "d"(y[3]));
    memcpy(d, y, 32);
  }
  if (PRODUCT == 7) {
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : WORDS(d) : HELD(a), "r"(b[0]), "r"(b[1]), HELD(d));
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : WORDS(e) : HELD(a), "r"(b[2]), "r"(b[3]), HELD(e));
  }
}

template <int COPY, int AHEAD, int PRODUCT, int EARLY>
__global__ void pipeline(const unsigned char* in, Out* all) {
  TILES
  const U lane = threadIdx.x % 32;
  Out& out = all[blockIdx.x];
  in += (size_t)blockIdx.x * kSteps * kStage;
  U d[8] = {};
  for (U t = 0; t < kSteps; t++) {
    __syncthreads();  // nobody uses the stage any more that the next copies go to
    bring<COPY>(tiles + t % kStages * kStage, in + (size_t)t * kStage);
    if (t < AHEAD) continue;
    asm volatile("cp.async.wait_group %0;" : : "n"(AHEAD + EARLY) : "memory");
    if (!EARLY) __syncthreads();
    use<PRODUCT>(tiles + (t - AHEAD) % kStages * kStage, t - AHEAD, d);
  }
  asm volatile("cp.async.wait_group 0;" : : : "memory");
  __syncthreads();
  for (U t = kSteps - AHEAD; t < kSteps; t++) use<PRODUCT>(tiles + t % kStages * kStage, t, d);
  __syncthreads();

  // Back to shared memory: one half turned over, the other as bytes by columns
  unsigned char *to = tiles + kStages * kStage + threadIdx.x / 32 * 1024;
  U r[4];
  for (int i = 0; i < 4; i++) asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r[i]) : "r"(d[i]));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" : : "r"(at(to + lane * 16)), HELD(r) : "memory");
  asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.b8 [%0], {%1,%2};" : : "l"(to + 512 + lane % 16 * 16), "r"(d[4]), "r"(d[5]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0+256], {%1,%2};" : : "r"(at(to + 512 + lane % 16 * 16)), "r"(d[6]), "r"(d[7]) : "memory");
  __syncthreads();
  for (int i = 0; i < 8; i++) out.d[threadIdx.x][i] = d[i];
  for (U i = threadIdx.x; i < kStage / 4; i += kThreads) out.stored[i] = ((const U*)(tiles + kStages * kStage))[i];
}

// Any bits in every fourth block. In the others FP16 or BF16 numbers near one, with a special value here and there.
static void fill(unsigned char* in, size_t bytes) {
  static const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x7BFF, 0x7C00, 0xFC00, 0x7C01, 0x7E00, 0x0080, 0x7F7F, 0x7F80, 0xFF80, 0x7F81, 0x7FC0};
  uint64_t x = 0;
  for (size_t i = 0; i < bytes / 2; i++) {
    uint64_t z = x += 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull, z = (z ^ z >> 27) * 0x94D049BB133111EBull, z ^= z >> 31;
    const size_t block = i * 2 / (kSteps * kStage);
    uint16_t v = (uint16_t)z;
    if (block % 4 == 1) v = (uint16_t)((v & 0x83FF) | (12 + (z >> 20 & 7)) << 10);
    if (block % 4 == 2) v = (uint16_t)((v & 0x807F) | (120 + (z >> 20 & 15)) << 7);
    if (block % 4 && !(z >> 32 & 4095)) v = special[z >> 48 & 15];
    memcpy(in + 2 * i, &v, 2);
  }
}

#ifndef __CUDACC__
template <int COPY, int AHEAD, int PRODUCT, int EARLY>
static void launch(const unsigned char* in, Out* out) {
  emu::run_grid({kBlocks, 1, 1}, {kThreads, 1, 1}, (kStages + 1) * kStage, [&] { pipeline<COPY, AHEAD, PRODUCT, EARLY>(in, out); });
}
#endif
#ifdef FAULTS
static std::vector<void (*)(const unsigned char*, Out*)> kernels;

// All kernels in their order without a fault, then with each. One gives again what it gave without the fault if it does not come to the statement,
// finds the memory as it was then, and does not follow a launch that came to it. Only such a one is not run again.
static int with_faults(const unsigned char* in, Out* out, FILE* file, const char* name) {
  struct Memory {
    Out out[kBlocks];
    unsigned char tiles[sizeof ::tiles];
    void take(const Out* o) { std::memcpy(out, o, sizeof out), std::memcpy(tiles, ::tiles, sizeof tiles); }
    void give(Out* o) const { std::memcpy(o, out, sizeof out), std::memcpy(::tiles, tiles, sizeof tiles); }
    bool is(const Out* o) const { return !std::memcmp(out, o, sizeof out) && !std::memcmp(tiles, ::tiles, sizeof tiles); }
  };
  std::vector<Memory> right(kernels.size() + 1);  // before each kernel, and after the last
  std::vector<std::array<bool, FAULTS>> comes(kernels.size());
  right[0].take(out);
  for (size_t k = 0; k < kernels.size(); k++) {
    std::memset(reached, 0, sizeof reached);
    kernels[k](in, out);
    std::memcpy(comes[k].data(), reached, sizeof reached);
    right[k + 1].take(out);
    std::fwrite(out, sizeof *out, kBlocks, file);
  }
  size_t launches = 0;
  for (wrong = 0; wrong < FAULTS; wrong++) {
    FILE* faulty = std::fopen((std::string(name) + "." + std::to_string(wrong)).c_str(), "wb");
    if (!faulty) return 2;
    right[0].give(out);
    for (size_t k = 0; k < kernels.size(); k++) {
      if (comes[k][wrong] || (k && comes[k - 1][wrong]) || !right[k].is(out)) kernels[k](in, out), launches++;
      else right[k + 1].give(out);
      std::fwrite(out, sizeof *out, kBlocks, faulty);
    }
    if (std::fclose(faulty)) return 6;
  }
  std::fprintf(stderr, "%zu launches with a fault\n", launches);
  return 0;
}
#endif

template <int COPY, int AHEAD, int PRODUCT, int EARLY>
static void one(const unsigned char* in, Out* out, FILE* file) {
#ifdef FAULTS
  (void)in, (void)out, (void)file, kernels.push_back(launch<COPY, AHEAD, PRODUCT, EARLY>);
#else
#ifdef __CUDACC__
  pipeline<COPY, AHEAD, PRODUCT, 0><<<kBlocks, kThreads>>>(in, out);
  if (cudaGetLastError() || cudaDeviceSynchronize()) std::fprintf(stderr, "launch failed\n"), std::exit(3);
#else
  launch<COPY, AHEAD, PRODUCT, EARLY>(in, out);
#endif
  std::fwrite(out, sizeof *out, kBlocks, file);
#endif
}
template <int COPY, int AHEAD, int PRODUCT>
static void all(const unsigned char* in, Out* out, FILE* file) {
  one<COPY, AHEAD, PRODUCT, 0>(in, out, file);
  if constexpr (PRODUCT < 7) all<COPY, AHEAD, PRODUCT + 1>(in, out, file);
  else if constexpr (AHEAD < 2) all<COPY, AHEAD + 1, 0>(in, out, file);
  else if constexpr (COPY < 4) all<COPY + 1, 0, 0>(in, out, file);
}

int main(int argc, char** argv) {
  const size_t bytes = (size_t)kBlocks * kSteps * kStage;
  unsigned char* in;
  Out* out;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) || !std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  if (cudaMallocHost(&in, bytes) || cudaMallocHost(&out, kBlocks * sizeof *out)) return 5;
#else
  emu::shared_region(tiles, sizeof tiles);
  in = (unsigned char*)std::aligned_alloc(64, bytes);
  out = (Out*)std::calloc(kBlocks, sizeof *out);
#endif
  FILE* file = argc > 1 ? std::fopen(argv[1], "wb") : nullptr;
  if (!file) return 2;
  fill(in, bytes);
#ifndef __CUDACC__
  if (argc > 2) one<3, 1, 0, 1>(in, out, file);
  else
#endif
    all<0, 0, 0>(in, out, file);
#ifdef FAULTS
  if (const int status = with_faults(in, out, file, argv[1])) return status;
#endif
  return std::fclose(file) ? 6 : 0;
}
