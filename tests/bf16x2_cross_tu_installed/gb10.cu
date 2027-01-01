// SPDX-License-Identifier: Apache-2.0
// GB10 capture: runs the cases of this fixture in a kernel and prints the same lines as the host check.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "cuda error line %d\n", __LINE__); std::exit(3); } } while (0)
template <class T> T* dev_copy(const T* h, size_t n) { T* d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> void host_copy(T* h, const T* d, size_t n) { CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost)); }
#include <cstdlib>
struct R { unsigned char b[4]; uint32_t w; uint16_t lo, hi; uint32_t fx, fy; };
__device__ R make(__nv_bfloat162 v){ R r; memcpy(r.b,&v,4); memcpy(&r.w,&v,4); r.lo=__bfloat16_as_ushort(__low2bfloat16(v)); r.hi=__bfloat16_as_ushort(__high2bfloat16(v));
  const float2 f=__bfloat1622float2(v); r.fx=__float_as_uint(f.x); r.fy=__float_as_uint(f.y); return r; }
__device__ __nv_bfloat162 halves(uint16_t a, uint16_t b){ return __halves2bfloat162(__ushort_as_bfloat16(a), __ushort_as_bfloat16(b)); }
__constant__ uint16_t hp_c[4][2]={{0x3F80u,0xBF80u},{0x0001u,0x0080u},{0x7F7Fu,0x7F80u},{0x7FC1u,0xFF81u}};
__constant__ uint32_t fp_c[5][2]={{0x3F808000u,0x3F818000u},{0xBF808001u,0x3F807FFFu},{0x00008000u,0x80008000u},{0x7F7F8000u,0xFF7F7FFFu},{0x7F800000u,0xFFC00001u}};
__constant__ uint16_t ar_c[8][2]={{0x0000u,0x8000u},{0x8000u,0x0000u},{0x0001u,0x8001u},{0x0080u,0x8080u},{0x3F80u,0xC000u},{0x7F7Fu,0xFF7Fu},{0x7F80u,0xFF80u},{0x7FC1u,0xFF81u}};
__constant__ uint16_t ab_c[4]={0x3F80u,0x4000u,0xC040u,0xC080u};
__global__ void k(R* o){ int n=0;



  for(int i=0;i<4;++i) o[n++]=make(halves(hp_c[i][0],hp_c[i][1]));
  for(int i=0;i<5;++i){ const float x=__uint_as_float(fp_c[i][0]), y=__uint_as_float(fp_c[i][1]); o[n++]=make(__floats2bfloat162_rn(x,y)); o[n++]=make(__float22bfloat162_rn(float2{x,y})); }
  const __nv_bfloat162 a=halves(ab_c[0],ab_c[1]), b=halves(ab_c[2],ab_c[3]);
  o[n++]=make(__lows2bfloat162(a,b)); o[n++]=make(__highs2bfloat162(a,b)); o[n++]=make(__low2bfloat162(a)); o[n++]=make(__high2bfloat162(b));
  for(int i=0;i<8;++i) o[n++]=make(halves(ar_c[i][0],ar_c[i][1])); }
int main(){ constexpr int L=26; R* d; CK(cudaMalloc(&d,sizeof(R)*L)); k<<<1,1>>>(d); R h[L]; host_copy(h,d,L);
  const char* tags[L]; int n=0; for(int i=0;i<4;++i) tags[n++]="halves"; for(int i=0;i<5;++i){ tags[n++]="floats_rn"; tags[n++]="float2_rn"; }
  tags[n++]="lows"; tags[n++]="highs"; tags[n++]="low2"; tags[n++]="high2"; for(int i=0;i<8;++i) tags[n++]="arr";
  for(int i=0;i<L;++i) std::printf("%s %02x%02x%02x%02x %08x %04x %04x %08x %08x\n",tags[i],h[i].b[0],h[i].b[1],h[i].b[2],h[i].b[3],h[i].w,unsigned(h[i].lo),unsigned(h[i].hi),h[i].fx,h[i].fy); }
