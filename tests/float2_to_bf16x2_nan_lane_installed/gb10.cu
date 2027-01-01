#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
struct Case { const char* name; uint32_t x, y; };
static const Case kCases[] = {
 {"qnan_one",0x7FC00000u,0x3F800000u},{"one_qnan",0x3F800000u,0x7FC00000u},{"nqnan_m2p5",0xFFC00001u,0xC0200000u},
 {"m2p5_nqnan",0xC0200000u,0xFFC00001u},{"snan_nz",0x7F800001u,0x80000000u},{"pz_nsnan",0x00000000u,0xFF800001u},
 {"all1_maxfin",0xFFFFFFFFu,0x7F7F0000u},{"nmax_all1",0xFF7F0000u,0xFFFFFFFFu},{"qnan_ninf",0x7FC00000u,0xFF800000u},
 {"pinf_snan",0x7F800000u,0x7F800001u},{"both_nan",0x7F800001u,0xFFC00001u},{"fin_pair",0x3F800000u,0xBF800000u}};
constexpr int N = sizeof(kCases)/sizeof(kCases[0]);
struct R { unsigned char b[4]; uint32_t w; uint16_t lx, hy; int nlx, nhy; uint16_t plo, phi; };
__device__ R make(__nv_bfloat162 v) {
  R r; memcpy(r.b,&v,4); memcpy(&r.w,&v,4);
  const __nv_bfloat16 lx = __low2bfloat16(v), hy = __high2bfloat16(v); const __nv_bfloat162 np = __hisnan2(v);
  r.lx=__bfloat16_as_ushort(lx); r.hy=__bfloat16_as_ushort(hy); r.nlx=__hisnan(lx)?1:0; r.nhy=__hisnan(hy)?1:0;
  r.plo=__bfloat16_as_ushort(__low2bfloat16(np)); r.phi=__bfloat16_as_ushort(__high2bfloat16(np)); return r;
}
__global__ void k(const uint32_t* in, R* out) {
  int i = threadIdx.x; if (i >= N) return;
  const float fx = __uint_as_float(in[2*i]), fy = __uint_as_float(in[2*i+1]);
  out[2*i] = make(__float22bfloat162_rn(float2{fx, fy}));
  out[2*i+1] = make(__floats2bfloat162_rn(fx, fy));
}
static void emit(const char* tag, const char* name, const R& r) {
  std::printf("%s %s %02x%02x%02x%02x %08x %04x %04x %d %d %04x %04x\n", tag, name,
    unsigned(r.b[0]),unsigned(r.b[1]),unsigned(r.b[2]),unsigned(r.b[3]), r.w, unsigned(r.lx), unsigned(r.hy), r.nlx, r.nhy, unsigned(r.plo), unsigned(r.phi));
}
int main() {
  uint32_t in[2*N]; for (int i=0;i<N;++i){in[2*i]=kCases[i].x; in[2*i+1]=kCases[i].y;}
  uint32_t* din; R* dout; R out[2*N];
  if (cudaMalloc(&din,sizeof(in)) || cudaMalloc(&dout,sizeof(out))) return 1;
  cudaMemcpy(din,in,sizeof(in),cudaMemcpyHostToDevice); k<<<1,64>>>(din,dout);
  if (cudaGetLastError() || cudaMemcpy(out,dout,sizeof(out),cudaMemcpyDeviceToHost)) return 2;
  for (int i=0;i<N;++i){ emit("float2_rn",kCases[i].name,out[2*i]); emit("floats_rn",kCases[i].name,out[2*i+1]); }
}
