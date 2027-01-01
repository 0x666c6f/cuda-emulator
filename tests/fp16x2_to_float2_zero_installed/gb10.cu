#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
struct Case { const char* name; uint16_t x, y; };
static const Case kCases[] = {
 {"pz_nz",0x0000u,0x8000u},{"nz_pz",0x8000u,0x0000u},{"pz_pz",0x0000u,0x0000u},{"nz_nz",0x8000u,0x8000u},
 {"pz_pminsub",0x0000u,0x0001u},{"nminsub_nz",0x8001u,0x8000u},{"pmaxsub_nz",0x03FFu,0x8000u},{"pz_nmaxsub",0x0000u,0x83FFu},
 {"sub_asym1",0x0001u,0x8002u},{"sub_asym2",0x8003u,0x03FFu},{"sub_asym3",0x0200u,0x8201u},{"sub_asym4",0x83FFu,0x0001u},
 {"sub_norm_p",0x03FFu,0x0400u},{"norm_sub_n",0x8400u,0x83FFu},{"max_nz",0x7BFFu,0x8000u},{"pz_ninf",0x0000u,0xFC00u}};
constexpr int N = sizeof(kCases)/sizeof(kCases[0]);
__global__ void k(const uint16_t* in, uint32_t* out) {
  int i = threadIdx.x; if (i >= N) return;
  const __half2 h = __halves2half2(__ushort_as_half(in[2*i]), __ushort_as_half(in[2*i+1]));
  const float2 f2 = __half22float2(h);
  out[4*i] = __float_as_uint(f2.x); out[4*i+1] = __float_as_uint(f2.y);
  out[4*i+2] = __float_as_uint(__low2float(h)); out[4*i+3] = __float_as_uint(__high2float(h));
}
int main() {
  uint16_t in[2*N]; for (int i=0;i<N;++i){in[2*i]=kCases[i].x; in[2*i+1]=kCases[i].y;}
  uint16_t* din; uint32_t* dout; uint32_t out[4*N];
  if (cudaMalloc(&din,sizeof(in)) || cudaMalloc(&dout,sizeof(out))) return 1;
  cudaMemcpy(din,in,sizeof(in),cudaMemcpyHostToDevice); k<<<1,64>>>(din,dout);
  if (cudaGetLastError() || cudaMemcpy(out,dout,sizeof(out),cudaMemcpyDeviceToHost)) return 2;
  for (int i=0;i<N;++i) std::printf("h2f2 %s %08x %08x %08x %08x\n",kCases[i].name,out[4*i],out[4*i+1],out[4*i+2],out[4*i+3]);
}
