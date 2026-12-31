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
__constant__ P32 kF32[5]={{0x37000000u,0x37800000u},{0xBF880000u,0x3FC80000u},{0x47700000u,0x47780000u},{0x7F800000u,0xBF800000u},{0xFFC00000u,0x00000000u}};
__constant__ P64 kF64[5]={{0x3EE0000000000000ull,0x3EF0000000000000ull},{0xBFF1000000000000ull,0x3FF9000000000000ull},{0x40EE000000000000ull,0x40EF000000000000ull},{0x7FF0000000000000ull,0xBFF0000000000000ull},{0xFFF8000000000000ull,0x0000000000000000ull}};
__constant__ P16 kF16[5]={{0x0080u,0x0100u},{0xBC40u,0x3E40u},{0x7B80u,0x7BC0u},{0x7C00u,0xBC00u},{0xFE00u,0x0000u}};
__constant__ P16 kBf[5]={{0x3700u,0x3780u},{0xBF88u,0x3FC8u},{0x4770u,0x4778u},{0x7F80u,0xBF80u},{0xFFC0u,0x0000u}};
__constant__ uint16_t kSp[8]={0x0100u,0x0001u,0xF700u,0x00F7u,0xF8F7u,0xF7F8u,0xFFF8u,0xF8FFu};
struct R { uint16_t raw, hx, hy, bx, by; };
__device__ R wid(__nv_fp8x2_storage_t raw){ __half2_raw h=__nv_cvt_ue5m3x2_to_halfraw2(raw); __nv_bfloat162_raw b=__nv_cvt_ue5m3x2_to_bf162raw(raw); return R{raw,h.x,h.y,b.x,b.y}; }
__global__ void k(R* o){ const __nv_saturation_t S[2]={__NV_NOSAT,__NV_SATFINITE}; const cudaRoundMode M[4]={cudaRoundNearest,cudaRoundZero,cudaRoundPosInf,cudaRoundMinInf}; int n=0;
  for(int s=0;s<2;++s) for(int m=0;m<4;++m){
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_float2_to_ue5m3x2(float2{__uint_as_float(kF32[i].x),__uint_as_float(kF32[i].y)},S[s],M[m]));
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_double2_to_ue5m3x2(double2{__longlong_as_double(kF64[i].x),__longlong_as_double(kF64[i].y)},S[s],M[m]));
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_half2raw_to_ue5m3x2(__half2_raw{kF16[i].x,kF16[i].y},S[s],M[m]));
    for(int i=0;i<5;++i) o[n++]=wid(__nv_cvt_bfloat162raw_to_ue5m3x2(__nv_bfloat162_raw{kBf[i].x,kBf[i].y},S[s],M[m])); }
  for(int i=0;i<8;++i) o[n++]=wid(kSp[i]); }
int main(){ constexpr int L=168; R* d; CK(cudaMalloc(&d,sizeof(R)*L)); k<<<1,1>>>(d); R h[L]; host_copy(h,d,L);
  const char* sn[2]={"nosat","sat"}; const char* mn[4]={"rn","rz","ru","rd"}; const char* tg[4]={"f32x2","f64x2","f16x2","bf16x2"}; int n=0;
  for(int s=0;s<2;++s) for(int m=0;m<4;++m) for(int t=0;t<4;++t) for(int i=0;i<5;++i,++n) std::printf("%s %s %s %04x %04x %04x %04x %04x\n",tg[t],sn[s],mn[m],unsigned(h[n].raw),unsigned(h[n].hx),unsigned(h[n].hy),unsigned(h[n].bx),unsigned(h[n].by));
  for(int i=0;i<8;++i,++n) std::printf("sp raw none %04x %04x %04x %04x %04x\n",unsigned(h[n].raw),unsigned(h[n].hx),unsigned(h[n].hy),unsigned(h[n].bx),unsigned(h[n].by)); }
