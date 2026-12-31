// SPDX-License-Identifier: Apache-2.0
// ldmatrix with one or two matrices: the first 8 or 16 lanes of the warp give the rows, and the place that another lane has in the address register is not read. So a lane may store
// there with no barrier. In the place of the last lane that gives a row it may not. The same source runs on a GB10 with nvcc and through tools/inline_ptx.py.
//   idle_loads IN OUT                      each form, each lane without a row, a store at its place before the load and behind it. IN is a case of tests/mma_rows
//   idle_loads IN OUT FORM LANE BEHIND     one launch, with the store at the place of LANE
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define ROWS __shared__ __align__(16) unsigned char rows[2048];
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
alignas(64) static unsigned char rows[1 << 14];
#define ROWS
#endif

typedef uint32_t U;
struct Case {
  U offset[32], r[32][4];
  unsigned char shared[2048];
};
struct Out {
  U r[32][4];
};

template <int FORM>
__global__ void load(const Case* in, Out* out, U lane, U behind) {
  ROWS
  const U t = threadIdx.x, writer = lane ? 0 : 1;
  for (U i = t; i < 512; i += 32) ((U*)rows)[i] = ((const U*)in->shared)[i];
  __syncwarp();
  volatile U* const place = (volatile U*)(rows + in->offset[lane]) + lane % 4;
  const U other = ~((const U*)(in->shared + in->offset[lane]))[lane % 4];
  void* const p = rows + in->offset[t];
  U r[4];
  for (int i = 0; i < 4; i++) r[i] = in->r[t][i];
  if (t == writer && !behind) *place = other;
  if (FORM == 0) asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r[0]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (FORM == 1) asm volatile("ldmatrix.sync.aligned.m8n8.x1.b16 {%0}, [%1];" : "=r"(r[0]) : "l"(p) : "memory");
  if (FORM == 2) asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];" : "=r"(r[0]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (FORM == 3) asm volatile("ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {%0}, [%1];" : "=r"(r[0]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (FORM == 4) asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (FORM == 5) asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.b8 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(p) : "memory");
  if (FORM == 6) asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (FORM == 7) asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(p) : "memory");
  if (FORM == 8) asm volatile("ldmatrix.sync.aligned.m8n16.x2.shared.b8x16.b6x16_p32 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"((U)__cvta_generic_to_shared(p)) : "memory");
  if (t == writer && behind) *place = other;
  for (int i = 0; i < 4; i++) out->r[t][i] = r[i];
}

template <int FORM>
static void one(const Case* in, Out* out, U lane, U behind, FILE* file) {
#ifdef __CUDACC__
  load<FORM><<<1, 32>>>(in, out, lane, behind);
  if (cudaGetLastError() || cudaDeviceSynchronize()) std::fprintf(stderr, "launch failed\n"), std::exit(3);
#else
  emu::run_grid({1, 1, 1}, {32, 1, 1}, sizeof in->shared, [&] { load<FORM>(in, out, lane, behind); });
#endif
  std::fwrite(out, sizeof *out, 1, file);
}
template <int FORM>
static void all(const Case* in, Out* out, FILE* file, const U* only) {
  if (!only)
    for (U behind = 0; behind < 2; behind++)
      for (U lane = FORM < 4 ? 8 : 16; lane < 32; lane++) one<FORM>(in, out, lane, behind, file);
  else if (only[0] == FORM) one<FORM>(in, out, only[1], only[2], file);
  if constexpr (FORM < 8) all<FORM + 1>(in, out, file, only);
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 6) return 2;
  Case* in;
  Out* out;
#ifdef __CUDACC__
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) || !std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  if (cudaMallocHost(&in, sizeof *in) || cudaMallocHost(&out, sizeof *out)) return 5;
#else
  emu::shared_region(rows, sizeof rows);
  in = new Case, out = new Out;
#endif
  FILE *from = std::fopen(argv[1], "rb"), *file = std::fopen(argv[2], "wb");
  if (!from || !file || std::fread(in, sizeof *in, 1, from) != 1) return 6;
  U only[3] = {};
  for (int i = 3; i < argc; i++) only[i - 3] = (U)std::atoi(argv[i]);
  if (only[0] > 8 || only[1] > 31 || only[2] > 1) return 2;
  all<0>(in, out, file, argc > 3 ? only : nullptr);
  return std::fclose(file) ? 7 : 0;
}
