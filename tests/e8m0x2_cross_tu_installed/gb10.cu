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
struct P32{uint32_t x,y;}; struct P64{uint64_t x,y;}; struct P16{uint16_t x,y;};
__constant__ P32 kF32[5]={{0x00400000u,0x00600000u},{0x3F800000u,0x3FC00000u},{0x7F000000u,0x7F000001u},{0x7F800000u,0x3F800000u},{0xFFC00000u,0x00400000u}};
__constant__ P64 kF64[5]={{0x3800000000000000ull,0x3808000000000000ull},{0x3FF0000000000000ull,0x3FF8000000000000ull},{0x47E0000000000000ull,0x47F0000000000000ull},{0x7FF0000000000000ull,0x3FF0000000000000ull},{0xFFF8000000000000ull,0x3800000000000000ull}};
__constant__ P16 kBf[5]={{0x0040u,0x0060u},{0x3F80u,0x3FC0u},{0x7F00u,0x7F01u},{0x7F80u,0x3F80u},{0xFFC0u,0x0040u}};
__constant__ uint16_t kSp[8]={0xFF00u,0x00FFu,0x0100u,0x0001u,0xFFFEu,0xFEFFu,0xFE7Fu,0x7FFEu};
struct R { uint16_t raw, bx, by; };
__device__ R wid(__nv_fp8x2_storage_t raw){ __nv_bfloat162_raw b=__nv_cvt_e8m0x2_to_bf162raw(raw); return R{raw,b.x,b.y}; }
__global__ void k(R* o){ const __nv_saturation_t S[2]={__NV_NOSAT,__NV_SATFINITE}; const cudaRoundMode M[4]={cudaRoundNearest,cudaRoundZero,cudaRoundPosInf,cudaRoundMinInf}; int n=0;
  for(int s=0;s<2;++s) for(int m=0;m<4;++m){
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_float2_to_e8m0x2(float2{__uint_as_float(kF32[i].x),__uint_as_float(kF32[i].y)},S[s],M[m]));
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_double2_to_e8m0x2(double2{__longlong_as_double(kF64[i].x),__longlong_as_double(kF64[i].y)},S[s],M[m]));
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_bfloat162raw_to_e8m0x2(__nv_bfloat162_raw{kBf[i].x,kBf[i].y},S[s],M[m])); }
  for(int i=0;i<8;++i) o[n++]=wid(kSp[i]); }
int main(){ constexpr int L=128; R* d; CK(cudaMalloc(&d,sizeof(R)*L)); k<<<1,1>>>(d); R h[L]; host_copy(h,d,L);
  const char* sn[2]={"nosat","sat"}; const char* mn[4]={"rn","rz","ru","rd"}; const char* tg[3]={"f32x2","f64x2","bf16x2"}; int n=0;
  for(int s=0;s<2;++s) for(int m=0;m<4;++m) for(int t=0;t<3;++t) for(int i=0;i<5;++i,++n) std::printf("%s %s %s %04x %04x %04x\n",tg[t],sn[s],mn[m],unsigned(h[n].raw),unsigned(h[n].bx),unsigned(h[n].by));
  for(int i=0;i<8;++i,++n) std::printf("sp raw none %04x %04x %04x\n",unsigned(h[n].raw),unsigned(h[n].bx),unsigned(h[n].by)); }
