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
struct Case { const char* name; uint16_t x, y; };
static const Case kCases[] = {
 {"pz_nz",0x0000u,0x8000u},{"nz_pz",0x8000u,0x0000u},{"pz_pz",0x0000u,0x0000u},{"nz_nz",0x8000u,0x8000u},
 {"pz_mone",0x0000u,0xBC00u},{"m1p5_nz",0xBE00u,0x8000u},{"nsub_pz",0x8001u,0x0000u},{"nz_mmax",0x8000u,0xFBFFu},
 {"one_m2",0x3C00u,0xC000u},{"m0p25_max",0xB400u,0x7BFFu},{"pnorm_nsub",0x0400u,0x8001u},{"m3p5_0p5",0xC300u,0x3800u},
 {"ninf_nz",0xFC00u,0x8000u},{"pz_ninf",0x0000u,0xFC00u}};
constexpr int N = sizeof(kCases)/sizeof(kCases[0]);
struct R { unsigned char b[4]; uint16_t lo, hi; };
__device__ R make(__half2 v) { R r; memcpy(r.b,&v,4); r.lo=__half_as_ushort(__low2half(v)); r.hi=__half_as_ushort(__high2half(v)); return r; }
__global__ void k(const uint16_t* in, R* out) { int i=threadIdx.x; if (i>=N) return;
  const __half2 v = __halves2half2(__ushort_as_half(in[2*i]), __ushort_as_half(in[2*i+1]));
  const __half2 a1 = __habs2(v); out[2*i]=make(a1); out[2*i+1]=make(__habs2(a1)); }
static void emit(const char* t, const char* n, const R& r) { std::printf("%s %s %02x%02x%02x%02x %04x %04x\n", t, n, r.b[0], r.b[1], r.b[2], r.b[3], unsigned(r.lo), unsigned(r.hi)); }
int main() { uint16_t in[2*N]; for (int i=0;i<N;++i){in[2*i]=kCases[i].x; in[2*i+1]=kCases[i].y;}
  uint16_t* d=dev_copy(in,2*N); R* o; CK(cudaMalloc(&o,sizeof(R)*2*N)); k<<<1,64>>>(d,o); R h[2*N]; host_copy(h,o,2*N);
  for (int i=0;i<N;++i){ emit("habs2",kCases[i].name,h[2*i]); emit("habs2_idemp",kCases[i].name,h[2*i+1]); } }
