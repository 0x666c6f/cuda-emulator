#include <cuda_fp16.h>
#include <cuda_bf16.h>
__global__ void k(const half* a, const half2* b, const __nv_bfloat16* c, const __nv_bfloat162* d, unsigned short* o, half2* p) {
  __shared__ half s; (void)s;
  half x = __ldg(a); half2 y = __ldg(b); __nv_bfloat16 z = __ldg(c); __nv_bfloat162 w = __ldg(d);
  o[0] = __half_as_ushort(x); p[0] = y; (void)z; (void)w;
  x = __shfl_down_sync(0xffffffffu, x, 1); y = __shfl_down_sync(0xffffffffu, y, 1); z = __shfl_down_sync(0xffffffffu, z, 1); w = __shfl_down_sync(0xffffffffu, w, 1);
}
