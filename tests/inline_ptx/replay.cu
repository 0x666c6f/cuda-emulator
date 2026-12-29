// SPDX-License-Identifier: Apache-2.0
// Compile this file with nvcc for the capture and with the inline PTX pass for CTest.
// Rows are raw little-endian words. Never compare via floating-point equality.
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
#include "table.h"
#endif

using U = uint32_t;
using L = uint64_t;
constexpr U scalars = 1u << 20, fragments = 2048 * 32, transfers = 64 * 32;
constexpr U lanes = 32;

__global__ void convert(const U* in, U* out) {
  for (U i = threadIdx.x; i < scalars; i += blockDim.x) {
    const U* x = in + i * 5;
    U* y = out + i * 7;
    const float h = __uint_as_float(x[0]), l = __uint_as_float(x[1]);
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(y[0]) : "f"(h), "f"(l));
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(y[1]) : "f"(l), "f"(h));
    asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(y[2]) : "r"(x[2]), "r"(x[3]));
    asm("{\n .reg .b8 t; cvt.u8.u32 t,%1;\n cvt.rn.f16x2.e2m1x2 %0,t; }"
        : "=r"(y[3]) : "r"(x[4]));
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(y[4]) : "h"(uint16_t(x[4])));
    asm("{ .reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q,%1,%2; cvt.u32.u16 %0,q; }"
        : "=r"(y[5]) : "f"(h), "f"(l));
    asm("cvt.u32.u16 %0,%1;" : "=r"(y[6]) : "h"(uint16_t(x[4])));
  }
}

// Run these separately so a missing recording has to name each instruction.
__global__ void approximate(const U* in, U* out, U which) {
  for (U i = threadIdx.x; i < scalars; i += blockDim.x) {
    float x = __uint_as_float(in[5 * i]), y;
    if (which == 0) asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    else if (which == 1) asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    else asm volatile("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    out[i] = __float_as_uint(y);
  }
}

#define A_AND_B "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5])
#define ACCUM "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
#define INTEGER_OUT "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
__global__ void matrix(const U* in, U* out) {
  const U i = blockIdx.x * lanes + threadIdx.x;
  const U* x = in + i * 12;
  U* y = out + i * 24;
  float c[4];
  for (U j = 0; j < 4; ++j) c[j] = __uint_as_float(x[6+j]);
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : ACCUM : A_AND_B);
  for (U j = 0; j < 4; ++j) y[j] = __float_as_uint(c[j]);
  const float zero = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : A_AND_B, "f"(zero));
  for (U j = 0; j < 4; ++j) y[4+j] = __float_as_uint(c[j]);
  for (U j = 0; j < 4; ++j) c[j] = __uint_as_float(x[6+j]);
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
               : ACCUM : A_AND_B, "r"(x[10]), "r"(x[11]));
  for (U j = 0; j < 4; ++j) y[8+j] = __float_as_uint(c[j]);
  U* z = y + 12;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%11,%11};"
               : INTEGER_OUT : A_AND_B, "r"(x[6]), "r"(x[7]));
  z += 4;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
               : INTEGER_OUT : A_AND_B, "r"(x[6]), "r"(x[7]), "r"(x[8]), "r"(x[9]));
  z += 4;
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : INTEGER_OUT : A_AND_B, "r"(x[6]));
}
#undef A_AND_B
#undef ACCUM
#undef INTEGER_OUT

template<int N> __device__ void wait_for() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

#define FOUR(i) "=r"(y[i]), "=r"(y[i+1]), "=r"(y[i+2]), "=r"(y[i+3])
__global__ void memory(const U* in, U* out) {
  extern __shared__ __align__(128) U rows[];
  const U lane = threadIdx.x, i = blockIdx.x * lanes + lane;
  const U* x = in + i * 8;
  U* y = out + i * 71;
  L first, last, w;
  asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(first));
  asm("createpolicy.fractional.L2::evict_last.b64 %0,1.0;" : "=l"(last));
  asm volatile("prefetch.global.L2 [%0];" :: "l"(x));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  y[0] = U(first); y[1] = U(first >> 32); y[2] = U(last); y[3] = U(last >> 32);
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(y[4]) : "l"(x));
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0,[%1],%2;" : "=r"(y[5]) : "l"(x+1), "l"(first));
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b64 %0,[%1],%2;" : "=l"(w) : "l"(x+2), "l"(last));
  y[6] = U(w); y[7] = U(w >> 32);
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3},[%4],%5;"
      : FOUR(8) : "l"(x+4), "l"(first));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3},[%4],%5;"
               : FOUR(12) : "l"(x), "l"(last) : "memory");
  asm("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
      : FOUR(16), FOUR(20) : "l"(x));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
               : FOUR(24) : "l"(x+4), "l"(last));
  asm("ld.global.nc.L1::no_allocate.L2::256B.b32 %0,[%1];" : "=r"(y[28]) : "l"(x+7));
  asm("ld.global.nc.L1::no_allocate.L2::256B.b64 %0,[%1];" : "=l"(w) : "l"(x+4));
  y[29] = U(w); y[30] = U(w >> 32);
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];" : FOUR(31) : "l"(x));
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];" : FOUR(35) : "l"(x+4));

  U* dst = rows + lane * 16;
  const U a = U(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(a), "l"(x));
  asm volatile("cp.async.ca.shared.global [%0],[%1],8;" :: "r"(a+16), "l"(x+4));
  asm volatile("cp.async.ca.shared.global [%0],[%1],4;" :: "r"(a+24), "l"(x+6));
  asm volatile("cp.async.ca.shared.global [%0],[%1],4,%2;" :: "r"(a+28), "l"(x+7), "r"(i%5));
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;" :: "r"(a+32), "l"(x+4), "l"(first));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"
               :: "r"(a+48), "l"(x), "r"(i%17), "l"(last));
  asm volatile("cp.async.commit_group;");
  wait_for<1>();
  for (U j = 0; j < 8; ++j) y[39+j] = dst[j];
  wait_for<0>();
  __syncthreads();
  for (U j = 0; j < 8; ++j) y[47+j] = dst[8+j];
  const U row = U(__cvta_generic_to_shared(rows + ((lane * 7 + blockIdx.x) % 32) * 16));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
               : "=r"(y[55]), "=r"(y[56]) : "r"(row));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
               : FOUR(57) : "r"(row));
  __syncthreads();
  asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"(a), "l"(x+4), "r"(i%17));
  asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;" :: "r"(a+16), "l"(x), "r"(i%17));
  asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;" :: "r"(a+32), "l"(x+6), "r"(i%9));
  asm volatile("cp.async.commit_group;");
  wait_for<0>();
  for (U j = 0; j < 10; ++j) y[61+j] = dst[j];
}
#undef FOUR

using Words = std::vector<U>;
static U state = 0x19a7e23u;
static U next_word() {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}
static void save(const char* name, const Words& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(U), data.size(), f) != data.size() || fclose(f)) std::exit(2);
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(3);
  }
}
#else
alignas(128) thread_local U rows[4096];
#endif

// Both builds call the very same kernel definitions above.
template <class Launch>
static void run(const char* name, const Words& input, size_t count, Launch launch) {
  Words out(count, 0xcccccccc);
#ifdef __CUDACC__
  U *x, *y;
  check(cudaMalloc(&x, input.size() * sizeof(U)));
  check(cudaMalloc(&y, out.size() * sizeof(U)));
  check(cudaMemcpy(x, input.data(), input.size() * sizeof(U), cudaMemcpyHostToDevice));
  check(cudaMemset(y, 0xcc, out.size() * sizeof(U)));
  launch(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, out.size() * sizeof(U), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  // cudaMalloc meets the 32-byte alignment of the v8 load. A standard
  // vector need only be aligned to the element type.
  Words storage(input.size() + 7);
  U* aligned = storage.data() + ((-uintptr_t(storage.data()) & 31u) / sizeof(U));
  memcpy(aligned, input.data(), input.size() * sizeof(U));
  emu::weights(aligned, input.size() * sizeof(U));
  launch(aligned, out.data());
#endif
  save(name, out);
}

int main(int argc, char** argv) {
#ifdef __CUDACC__
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d runtime %d\n", p.name, p.major, p.minor, CUDART_VERSION);
  if (!strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
#else
  emu::shared_region(rows, sizeof rows);
  if (argc == 3 && !strcmp(argv[2], "--table")) {
    load_table();
    --argc;
  }
#endif
  Words a(scalars * 5), b(fragments * 12), c(transfers * 8);
  constexpr U tail[] = {0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x1000, 0xfff};
  for (U i = 0; i < scalars; ++i) {
    const U top = i & 0xffff;
    a[5*i] = i < 8 * 65536 ? (top << 16) | tail[i >> 16] : next_word();
    a[5*i+1] = i < 8 * 65536 ? ((~top) << 16) | tail[7 - (i >> 16)] : next_word();
    a[5*i+2] = (top << 16) | (65535 - top);
    a[5*i+3] = i < 65536 ? a[5*i+2] ^ 0x80008000u : next_word();
    a[5*i+4] = i | (next_word() << 16);
  }
  constexpr U edge[] = {0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc12345, 0xff811123, 1, 0x807fffff,
                        0x80008000, 0x7c00fc00, 0x7fff7fff, 0xffff8001, 0x7f807f80, 0x00010001, 0x7e007c01, 0x3c00bc00};
  for (U i = 0; i < fragments; ++i) {
    U* x = b.data() + i * 12;
    const U tile = i / lanes;
    for (U j = 0; j < 12; ++j) {
      U value = next_word();
      if (tile < 16) value = edge[(tile + j) % 16];
      else if (tile < 32) value = (i % lanes == 0 ? edge[tile-16] : 0);
      else if (tile % 2 == 0) {
        if (j < 6) value = (value & 0x83ff83ff) | 0x38003800;
        else if (j < 10) value = (value & 0x807fffff) | 0x3f000000;
        else value = 120 + value % 15;
      }
      x[j] = value;
    }
  }
  for (U& word : c) word = next_word();
  if (argc == 2) {
    const char* names[] = {"ex2", "rcp", "rsqrt"};
    for (U k = 0; k < 3; ++k)
      if (!strcmp(argv[1], names[k])) {
        run(names[k], a, scalars, [&](const U* x, U* y) {
#ifdef __CUDACC__
          approximate<<<1, 256>>>(x, y, k);
#else
          emu::run_grid(1, 256, 0, [&] { approximate(x, y, k); });
#endif
        });
        return 0;
      }
    return 5;
  }
  save("scalar.in", a);
  save("matrix.in", b);
  save("memory.in", c);
  run("scalar.out", a, scalars * 7, [&](const U* x, U* y) {
#ifdef __CUDACC__
    convert<<<1, 256>>>(x, y);
#else
    emu::run_grid(1, 256, 0, [&] { convert(x, y); });
#endif
  });
  run("matrix.out", b, fragments * 24, [&](const U* x, U* y) {
#ifdef __CUDACC__
    matrix<<<fragments / lanes, lanes>>>(x, y);
#else
    emu::run_grid(fragments / lanes, lanes, 0, [&] { matrix(x, y); });
#endif
  });
  run("memory.out", c, transfers * 71, [&](const U* x, U* y) {
#ifdef __CUDACC__
    memory<<<transfers / lanes, lanes, 2048>>>(x, y);
#else
    emu::run_grid(transfers / lanes, lanes, 2048, [&] { memory(x, y); });
#endif
  });
}
