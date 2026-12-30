// SPDX-License-Identifier: Apache-2.0
// Compile the original translation unit, including its host entry point.
// Only the test sets up memory and calls the four device kernels directly.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
#include "launch_ex.h"
#include "device_math.h"
#include "ptx_traps.h"
#else
#include <cuda_runtime.h>
#endif
#include "k05_router.cu"

namespace {
using U = uint32_t;
using BF = uint16_t;
using Words = std::vector<U>;
constexpr U sentinel = 0xc3c3c3c3u;
struct Shape { U e, d, rows, k, prune, ties; };
constexpr Shape shapes[] = {
    {512,3072,1,10,0,0}, {65,512,1,8,1,1}, {64,1024,3,6,0,0}, {129,1024,7,10,1,0},
    {512,3072,8,10,0,0}, {512,3072,11,10,0,0}, {255,1536,17,14,1,1}, {257,512,33,8,0,0},
    {96,768,65,16,1,0}, {128,512,16,32,0,1}};
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
alignas(128) thread_local U smem[12288], cnt_s[2048];
alignas(128) thread_local uint8_t sm[65536];
#else
void check(cudaError_t v) {
  if (v == cudaSuccess) return;
  fprintf(stderr,"%s\n", cudaGetErrorString(v));
  std::exit(2);
}
#endif

void save(FILE* f, const Words& data) {
  if (!f || fwrite(data.data(),4,data.size(),f) != data.size()) std::exit(2);
}

U step(U& x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

template <class K, class... Arg>
void invoke(K kernel, dim3 grid, U block, U bytes, Arg... args) {
  cudaLaunchConfig_t cfg = {grid, dim3(block), bytes, nullptr, nullptr, 0};
  if (cudaLaunchKernelEx(&cfg, kernel, args...) != 0) std::exit(3);
}

// Verify that the groups contain exactly the nonzero routes, ordered by
// (expert,token,slot), including rows beyond the first warp.
U grouping(const Words& out, U start, U e, U rows, U k) {
  const U* ids = out.data() + start;
  const U* weights = ids + rows*k;
  const U* groups = weights + rows*k;
  const U limit = e + (rows*k + 15) / 16;
  const U slots = e*32 + rows*k;
  const U* experts = groups + 1;
  const U* counts = experts + limit;
  const U* token = counts + limit;
  const U* slot = token + slots;
  const U* value = slot + slots;
  U total = 0, distinct = 0;
  for (U expert = 0; expert < e; ++expert) {
    U count = 0;
    for (U i = 0; i < rows*k; ++i) {
      if (ids[i] != expert || !(weights[i] & 0x7fffffffu)) continue;
      if (token[total] != i/k || slot[total] != i%k || value[total] != weights[i]) std::exit(4);
      ++total;
      ++count;
    }
    if (!count) continue;
    if (experts[distinct] != expert || counts[distinct] != count) std::exit(5);
    ++distinct;
  }
  if (groups[0] != distinct || !total || total > rows*k) std::exit(6);
  for (U i = 0; i < rows*k; ++i) {
    if (ids[i] == 0xffffffffu && (weights[i] & 0x7fffffffu)) std::exit(7);
    if (ids[i] >= e && ids[i] != 0xffffffffu) std::exit(8);
  }
  return total;
}

void one(Shape shape, U& state, FILE* src, FILE* dst) {
  const auto [e,d,rows,k,prune,ties] = shape;
  const U ng = e*d/2, nx = rows*d/2, m = rows*e;
  const U group_words = 1 + 2*(e + (rows*k + 15)/16) + 3*(32*e + rows*k);
  Words input(ng + nx + e + 32, sentinel), output(2*m + 2*rows*k + group_words + 32, sentinel);
  for (U i = 0; i < ng + nx; ++i)
    input[i] = 0x3c003c00u | (step(state) & 0x81ff81ffu);
  if (ties) {
    for (U j = 0; j + 1 < e; j += 2)
      memcpy(input.data()+(j+1)*d/2, input.data()+j*d/2, 2*d);
  }
  for (U i = 0; i < e; ++i)
    input[ng+nx+i] = ties ? 0u : (0x3b000000u | (step(state) & 0x80ffffffu));
  save(src,input);
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  U* x = input.data();
  U* y = output.data();
  emu::weights(x, 4*input.size());
  emu::shared_region(sm, sizeof(sm));
#else
  U* x;
  U* y;
  check(cudaMalloc(&x,4*input.size()));
  check(cudaMalloc(&y,4*output.size()));
  check(cudaMemcpy(x,input.data(),4*input.size(),cudaMemcpyHostToDevice));
  check(cudaMemcpy(y,output.data(),4*output.size(),cudaMemcpyHostToDevice));
#endif
  RouterP p{};
  p.gate = reinterpret_cast<BF*>(x);
  p.x = reinterpret_cast<BF*>(x + ng);
  p.bias = reinterpret_cast<float*>(x + ng + nx);
  p.logits = reinterpret_cast<float*>(y);
  p.ids = reinterpret_cast<int32_t*>(y + 2*m);
  p.weights = reinterpret_cast<float*>(y + 2*m + rows*k);
  p.g = spk_groups_view(y + 2*m + 2*rows*k,e,rows,k);
  p.e = e;
  p.d = d;
  p.rows = rows;
  p.wide = 1;
  p.top_k = k;
  p.routed_scale = 1.75f;
  p.row_sel = SPK_ROWS_ALL;
  p.prune = prune;
  p.cum_mass = 0.75f;
  p.min_k = 2;
  for (U r = 0; r < rows; r += 8) {
    RouterP q = p;
    q.x += r*d;
    q.logits += r*e;
    const U count = rows - r > 8 ? 8 : rows - r;
    const dim3 grid((e+3)/4);
    if (count == 1) invoke(k_router_gate<1,12>, grid, 128, 0, q, count);
    else if (count <= 3) invoke(k_router_gate<3,12>, grid, 128, 0, q, count);
    else invoke(k_router_gate<8,6>, grid, 128, 0, q, count);
  }
  RouterP q = p;
  q.logits += m;
  q.clear = 1;
  invoke(k_router_gate_rows, dim3((e+31)/32,(rows+7)/8), 512, 16*d, q);
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  emu::shared_region(smem, sizeof(smem));
#endif
  p.src = p.logits;
  p.logits = nullptr;
  invoke(k_router_select, dim3((rows+7)/8), 256, 4*(8*e+3*256+8), p, rows, U(rows <= 8));
  if (rows > 8) {
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
    emu::shared_region(cnt_s, sizeof(cnt_s));
#endif
    invoke(k_router_fill, dim3((e+7)/8), 256, 4*e, p);
  }
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
  emu::weights(nullptr,0);
#else
  check(cudaMemcpy(output.data(),y,4*output.size(),cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#endif
  save(dst,output);
  if (memcmp(output.data(),output.data()+m,4*m)) std::exit(9);
  for (U i = 0; i < 32; ++i) if (output[output.size()-1-i] != sentinel) std::exit(10);
  const U total = grouping(output,2*m,e,rows,k);
  printf("%u x %u x %u top %u, %u active, %zu words\n",e,d,rows,k,total,output.size());
}
}  // namespace

int main(int argc, char**) {
#ifndef CUDA_EMULATOR_TRANSLATE_PTX
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p,0));
  if (!strstr(p.name,"GB10") || p.major != 12 || p.minor != 1) return 11;
  printf("%s sm_%d%d runtime %d\n",p.name,p.major,p.minor,CUDART_VERSION);
#endif
  FILE* src = fopen("router.in","wb");
  FILE* dst = fopen("router.out","wb");
  U seed = argc == 1 ? 0xec7d9945u : 0x729fc50bu;
  for (Shape shape : shapes) one(shape,seed,src,dst);
  if (fclose(src) || fclose(dst)) return 12;
}
