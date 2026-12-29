#ifdef __CUDACC__
#include <cuda_runtime.h>
extern "C" __global__ void pairs(const float2 *in, float2 *out) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
#else
#include "fp32_pairs.h"
void pairs(const float2 *in, float2 *out, unsigned i) {
#endif
  const float2 x=in[3*i],y=in[3*i+1],z=in[3*i+2];
  out[12*i+0] = __ffma2_rn(x, y, z);
  out[12*i+1] = __ffma2_rz(x, y, z);
  out[12*i+2] = __ffma2_rd(x, y, z);
  out[12*i+3] = __ffma2_ru(x, y, z);
  out[12*i+4] = __fadd2_rn(x, y);
  out[12*i+5] = __fadd2_rz(x, y);
  out[12*i+6] = __fadd2_rd(x, y);
  out[12*i+7] = __fadd2_ru(x, y);
  out[12*i+8] = __fmul2_rn(x, y);
  out[12*i+9] = __fmul2_rz(x, y);
  out[12*i+10] = __fmul2_rd(x, y);
  out[12*i+11] = __fmul2_ru(x, y);
}
