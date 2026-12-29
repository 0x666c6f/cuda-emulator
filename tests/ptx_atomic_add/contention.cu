// SPDX-License-Identifier: Apache-2.0
// Concurrent floating additions must conserve the predecessor set of each
// component. There is deliberately no assertion of a single vector snapshot.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
using H = uint16_t;
constexpr U threads = 128, groups = 768;
struct alignas(16) Word { U v[4]; };
struct alignas(16) History { Word slot[5]; Word old[threads][5]; };

__global__ void panel(History* all) {
  extern __shared__ __align__(16) Word scratch[];
  const U thread = threadIdx.x;
  History& row = all[blockIdx.x];
  if (!thread) {
    for (U j = 0; j < 5; ++j) row.slot[j] = {};
    scratch[0] = {};
  }
  __syncthreads();
  Word* words = row.old[thread];
  U a, b, c, d;
  asm volatile("atom.global.add.v4.f32 {%0,%1,%2,%3},[%4],{%5,%6,%7,%8};"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(row.slot), "r"(0x3f800000u), "r"(0x40000000u), "r"(0xbf800000u), "r"(0xbf000000u)
               : "memory");
  words[0] = {{a,b,c,d}};
  asm volatile("atom.global.add.noftz.v4.f32 {%0,%1,%2,%3},[%4],{%5,%6,%7,%8};"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(row.slot + 1), "r"(1u), "r"(2u), "r"(3u), "r"(4u) : "memory");
  words[1] = {{a,b,c,d}};
  asm volatile("atom.add.noftz.f16x2 %0,[%1],%2;" : "=r"(a) : "l"(row.slot + 2), "r"(0x00020001u) : "memory");
  words[2] = {{a,0,0,0}};
  asm volatile("atom.add.noftz.bf16x2 %0,[%1],%2;" : "=r"(a) : "l"(row.slot + 3), "r"(0x00020001u) : "memory");
  words[3] = {{a,0,0,0}};
  H x, y;
  U ptr = U(__cvta_generic_to_shared(scratch));
  asm volatile("atom.shared.add.noftz.f16 %0,[%1],%2;" : "=h"(x) : "r"(ptr), "h"(H(1)) : "memory");
  asm volatile("atom.shared.add.noftz.bf16 %0,[%1],%2;" : "=h"(y) : "r"(ptr + 2u), "h"(H(1)) : "memory");
  words[4] = {{U(x) | (U(y) << 16),0,0,0}};
  __syncthreads();
  if (!thread) row.slot[4] = scratch[0];
}

#ifdef __CUDACC__
static void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr, "%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#else
alignas(16) thread_local Word scratch[1024];
#endif

static U component(const Word& v, U which, U k) {
  return which < 2 ? v.v[k] : H(v.v[0] >> (16 * k));
}

static U expected(U which, U k, U rank) {
  if (!rank) return 0;
  if (which == 0) {
    const float multiplier[] = {1,2,-1,-0.5f};
    const float value = rank * multiplier[k];
    U bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
  }
  // 128 increments of one or two BF16 subnormal units remain exact. Once
  // the exponent changes, both the accumulated value and step are even.
  return rank * (which == 4 ? 1 : k + 1);
}

static bool verify(const History& row, History& normalized) {
  for (U j = 0; j < 5; ++j) {
    const U count = j < 2 ? 4 : 2;
    for (U k = 0; k < count; ++k) {
      bool seen[threads] = {};
      if (component(row.slot[j], j, k) != expected(j,k,threads)) return false;
      for (U i = 0; i < threads; ++i) {
        const U old = component(row.old[i][j], j, k);
        U r = 0;
        while (r < threads && old != expected(j,k,r)) ++r;
        if (r == threads || seen[r]) return false;
        seen[r] = true;
        if (j < 2) normalized.old[r][j].v[k] = old;
        else normalized.old[r][j].v[0] |= old << (16 * k);
      }
    }
    normalized.slot[j] = row.slot[j];
    if (j >= 2) for (U k = 1; k < 4; ++k) {
      if (row.slot[j].v[k]) return false;
      for (U i = 0; i < threads; ++i) if (row.old[i][j].v[k]) return false;
    }
  }
  return true;
}

static void save(const char* name, const std::vector<History>& rows) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(rows.data(), sizeof(History), rows.size(), f) != rows.size() || fclose(f)) std::exit(2);
}

int main() {
  std::vector<History> raw(groups), normalized(groups);
  const size_t sm = sizeof(Word);
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  History* dst;
  check(cudaMalloc(&dst, groups * sizeof(History)));
  panel<<<groups, threads, sm>>>(dst);
  check(cudaGetLastError());
  check(cudaMemcpy(raw.data(), dst, groups * sizeof(History), cudaMemcpyDeviceToHost));
  check(cudaFree(dst));
#else
  emu::shared_region(scratch, sizeof(scratch));
  emu::run_grid(groups, threads, sm, [&] { panel(raw.data()); });
#endif
  save("contended.raw",raw);
  for (U j = 0; j < groups; ++j) {
    if (!verify(raw[j], normalized[j])) {
      printf("invalid predecessor set in group %u\n", j);
      return 1;
    }
  }
  save("histories.out",normalized);
  raw[0].old[1][1].v[2] = raw[0].old[0][1].v[2];
  History fault{};
  if (verify(raw[0],fault)) return 3;
  printf("%u per-component predecessor sets, duplicate caught\n",groups * 14);
}
