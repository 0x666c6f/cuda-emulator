// SPDX-License-Identifier: Apache-2.0
// One measurement of each raw binary32 word. Compress only by proved equality.
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>
using U = unsigned;
static_assert(sizeof(U)==4);
constexpr U N = 1u<<23, B = 256;
__global__ void measure(U bin, U* results) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error GB10 only
#endif
  const U i = threadIdx.x + blockIdx.x * blockDim.x;
  const float x = __uint_as_float((bin<<23) | i);
  float e, r, s;
  asm volatile("ex2.approx.ftz.f32 %0,%1;" : "=f"(e) : "f"(x));
  asm volatile("rcp.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x));
  asm volatile("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(s) : "f"(x));
  results[i] = __float_as_uint(e);
  results[N+i] = __float_as_uint(r);
  results[2*N+i] = __float_as_uint(s);
}
// For each output column, test constancy and translation of a saved column.
// Arithmetic is modulo 2^32. No numerical assumptions about the instruction.
__global__ void compress(const U* results, const U* ref, U* flags) {
  const U i = threadIdx.x + blockIdx.x * blockDim.x;
  const U c = blockIdx.y * N;
  const U v = results[c+i], first = results[c];
  const U different = (v != first) | (U(v-first != ref[c+i]-ref[c]) << 1);
  if (__syncthreads_or(different & 1) && threadIdx.x==0) atomicOr(flags+blockIdx.y,1);
  if (__syncthreads_or(different & 2) && threadIdx.x==0) atomicOr(flags+blockIdx.y,2);
}
void checked(cudaError_t status) {
  if(status!=cudaSuccess) {
    std::fprintf(stderr,"CUDA failure %s\n",cudaGetErrorString(status));
    std::exit(1);
  }
}
void emit(const U* v, U n) {
  if(std::fwrite(v,4,n,stdout)!=n) std::exit(6);
}
int main() {
  int devices;
  checked(cudaGetDeviceCount(&devices));
  if(devices!=1) return 3;
  cudaDeviceProp p{};
  checked(cudaGetDeviceProperties(&p,0));
  if(p.major!=12 || p.minor!=1 || !std::strstr(p.name,"GB10")) return 4;
  std::fprintf(stderr,"GB10 cc=12.1 runtime=%d\n",CUDART_VERSION);
  U *out=nullptr,*refs=nullptr,*flags=nullptr;
  constexpr size_t bytes=N*sizeof(U);
  checked(cudaMalloc(&out,3*bytes));
  checked(cudaMalloc(&refs,6*bytes));
  checked(cudaMalloc(&flags,3*sizeof(U)));
  std::vector<U> host(N);
  U base[2][3]{};
  U counts[3][3]{};
  for(U j=0;j<512;++j) {
    const U bin=j<2 ? 127+j : j<129 ? j-2 : j;
    const U which=(bin+1)&1u;
    U* ref=refs+which*3*N;
    measure<<<N/B,B>>>(bin,out);
    checked(cudaGetLastError());
    U different[3]={3,3,3};
    if(j<2) checked(cudaMemcpy(ref,out,3*bytes,cudaMemcpyDeviceToDevice));
    else {
      checked(cudaMemset(flags,0,sizeof different));
      compress<<<dim3(N/B,3),B>>>(out,ref,flags);
      checked(cudaGetLastError());
      checked(cudaMemcpy(different,flags,sizeof different,cudaMemcpyDeviceToHost));
    }
    for(U c=0;c<3;c++) {
      U first;
      checked(cudaMemcpy(&first,out+c*N,sizeof first,cudaMemcpyDeviceToHost));
      if(j<2) base[which][c]=first;
      const U kind=(different[c]&1)==0 ? 0 : different[c]==1 ? 1 : 2;
      const U hdr[4]={bin,c,kind,kind==1 ? first-base[which][c] : first};
      emit(hdr,4);
      if(kind==2) {
        checked(cudaMemcpy(host.data(),out+c*N,bytes,cudaMemcpyDeviceToHost));
        if(host[0]!=first) return 5;
        emit(host.data(),N);
      }
      ++counts[c][kind];
    }
  }
  checked(cudaFree(out)); checked(cudaFree(refs)); checked(cudaFree(flags));
  if(std::fflush(stdout)!=0) return 6;
  for(U c=0;c<3;c++) std::fprintf(stderr,"%u constant %u translated %u raw %u\n",c,counts[c][0],counts[c][1],counts[c][2]);
}
