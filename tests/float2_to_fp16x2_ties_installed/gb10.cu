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
struct Case { const char* name; uint32_t x, y; };
static const Case kCases[] = {
 {"sub_norm_tie_p",0x387FE000u,0x387FA000u},{"sub_norm_tie_n",0xB87FA000u,0xB87FE000u},{"sub_norm_nbr_p",0x387FDFFFu,0x387FE001u},
 {"sub_norm_nbr_n",0xB87FE001u,0xB87FDFFFu},{"min_sub_tie_p",0x33000000u,0x33C00000u},{"min_sub_tie_n",0xB3C00000u,0xB3000000u},
 {"min_sub_nbr",0x33000001u,0xB2FFFFFFu},{"tie_even_odd_p",0x3F801000u,0x3F803000u},{"tie_odd_even_p",0x3F803000u,0x3F801000u},
 {"tie_even_odd_n",0xBF801000u,0xBF803000u},{"tie_carry_p",0x3FFFF000u,0x3FFFD000u},{"tie_carry_n",0xBFFFD000u,0xBFFFF000u},
 {"nbr_below_above",0x3F800FFFu,0x3F801001u},{"ovf_tie_p",0x477FF000u,0x477FD000u},{"ovf_tie_n",0xC77FD000u,0xC77FF000u},
 {"signed_zeros",0x00000000u,0x80000000u}};
constexpr int N = sizeof(kCases)/sizeof(kCases[0]);
struct R { unsigned char b[4]; uint32_t w; uint16_t lo, hi; };
__device__ R make(__half2 v) { R r; memcpy(r.b,&v,4); memcpy(&r.w,&v,4); r.lo=__half_as_ushort(__low2half(v)); r.hi=__half_as_ushort(__high2half(v)); return r; }
__global__ void k(const uint32_t* in, R* out) { int i=threadIdx.x; if (i>=N) return;
  const float fx=__uint_as_float(in[2*i]), fy=__uint_as_float(in[2*i+1]);
  out[2*i]=make(__float22half2_rn(float2{fx,fy})); out[2*i+1]=make(__floats2half2_rn(fx,fy)); }
static void emit(const char* t, const char* n, const R& r) { std::printf("%s %s %02x%02x%02x%02x %08x %04x %04x\n", t, n, r.b[0], r.b[1], r.b[2], r.b[3], r.w, unsigned(r.lo), unsigned(r.hi)); }
int main() { uint32_t in[2*N]; for (int i=0;i<N;++i){in[2*i]=kCases[i].x; in[2*i+1]=kCases[i].y;}
  uint32_t* d=dev_copy(in,2*N); R* o; CK(cudaMalloc(&o,sizeof(R)*2*N)); k<<<1,64>>>(d,o); R h[2*N]; host_copy(h,o,2*N);
  for (int i=0;i<N;++i){ emit("float2_rn",kCases[i].name,h[2*i]); emit("floats_rn",kCases[i].name,h[2*i+1]); } }
