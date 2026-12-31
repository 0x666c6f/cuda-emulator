#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
struct Case { const char* name; uint16_t x, y; };
static const Case kCases[] = {
 {"fin_qnan",0x3F80u,0x7FC0u},{"qnan_fin",0x7FC0u,0x3F80u},{"nz_nqnan",0x8000u,0xFFC1u},{"nqnan_pz",0xFFC1u,0x0000u},
 {"snan_fin",0x7F81u,0x3F80u},{"mfin_nsnan",0xBF80u,0xFF81u},{"pinf_qnan",0x7F80u,0x7FC0u},{"nqnan_ninf",0xFFC1u,0xFF80u},
 {"max_pinf",0x7F7Fu,0x7F80u},{"ninf_mmax",0xFF80u,0xFF7Fu},{"both_nan1",0x7FC1u,0xFF81u},{"both_nan2",0x7FFFu,0xFFFFu},
 {"pz_nz",0x0000u,0x8000u},{"psub_mmax",0x0001u,0xFF7Fu}};
constexpr int N = sizeof(kCases)/sizeof(kCases[0]);
struct R { unsigned char b[4]; uint16_t lo, hi; int slo, shi; };
__global__ void k(const uint16_t* in, R* out) {
  int i = threadIdx.x; if (i >= N) return;
  const __nv_bfloat162 v = __halves2bfloat162(__ushort_as_bfloat16(in[2*i]), __ushort_as_bfloat16(in[2*i+1]));
  const __nv_bfloat162 p = __hisnan2(v);
  memcpy(out[i].b, &p, 4);
  out[i].lo = __bfloat16_as_ushort(__low2bfloat16(p)); out[i].hi = __bfloat16_as_ushort(__high2bfloat16(p));
  out[i].slo = __hisnan(__low2bfloat16(v)) ? 1 : 0; out[i].shi = __hisnan(__high2bfloat16(v)) ? 1 : 0;
}
int main() {
  uint16_t in[2*N]; for (int i=0;i<N;++i){in[2*i]=kCases[i].x; in[2*i+1]=kCases[i].y;}
  uint16_t* din; R* dout; R out[N];
  if (cudaMalloc(&din,sizeof(in)) || cudaMalloc(&dout,sizeof(out))) return 1;
  cudaMemcpy(din,in,sizeof(in),cudaMemcpyHostToDevice); k<<<1,64>>>(din,dout);
  if (cudaGetLastError() || cudaMemcpy(out,dout,sizeof(out),cudaMemcpyDeviceToHost)) return 2;
  for (int i=0;i<N;++i) std::printf("hisnan2 %s %02x%02x%02x%02x %04x %04x %d %d\n",kCases[i].name,
    unsigned(out[i].b[0]),unsigned(out[i].b[1]),unsigned(out[i].b[2]),unsigned(out[i].b[3]),unsigned(out[i].lo),unsigned(out[i].hi),out[i].slo,out[i].shi);
}
