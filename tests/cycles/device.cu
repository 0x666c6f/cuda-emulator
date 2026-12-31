// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../rounding/calls.h"

using U = unsigned;
constexpr U n = 1u << 23, rows = 1u << 18;

__global__ void trig(U bin, U* y) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __uint_as_float(bin*n+i);
  y[i] = __float_as_uint(__sin2pif(x));
  y[i+n] = __float_as_uint(__cos2pif(x));
}
__global__ void paired(U bin, U* y) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __uint_as_float(bin*n+i), s, c;
  __sincos2pif(x,&s,&c);
  y[i] = __float_as_uint(s);
  y[i+n] = __float_as_uint(c);
}
__global__ void flags(const U* y, const U* z, const U* base, U* different) {
  U j = blockIdx.y, start = j*n;
  U i = start + blockIdx.x * blockDim.x + threadIdx.x;
  U v = y[i];
  U diff = U(v!=y[start]) | (U(v-y[start] != base[i]-base[start])<<1) | (U(z[i]!=v)<<2);
  for (U bit=1;bit<8;bit*=2) {
    if (__syncthreads_or(diff&bit) && threadIdx.x==0) atomicOr(different+j,bit);
  }
}
__global__ void divides(const Input* in, uint64_t* out) {
  U i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __uint_as_float(in[i].s[0]), y = __uint_as_float(in[i].s[1]);
  double a = __longlong_as_double(in[i].d[0]), b = __longlong_as_double(in[i].d[1]);
  out[3*i] = __float_as_uint(__fdividef(x,y));
  out[3*i+1] = __float_as_uint(fdividef(x,y));
  out[3*i+2] = __double_as_longlong(fdivide(a,b));
}
void check(cudaError_t s) {
  if(s!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(s)); std::exit(1); }
}
void emit(FILE* f,const void* p,size_t bytes) {
  if(std::fwrite(p,1,bytes,f)!=bytes) std::exit(2);
}
int main() {
  int count;
  check(cudaGetDeviceCount(&count));
  if(count!=1) return 3;
  cudaDeviceProp d{};
  check(cudaGetDeviceProperties(&d,0));
  if(d.major!=12||d.minor!=1||!std::strstr(d.name,"GB10")) return 4;
  std::fprintf(stderr,"GB10 CUDA %d\n",CUDART_VERSION);
  std::vector<Input> in(rows);
  for(U i=0;i<rows;i++){
    in[i]=input(i);
    if(i>=65536 && i%4==0)
      in[i].s[1]=(in[i].s[1]&0x80000000u) | ((i&4 ? 0x7e800000u : 0x00800000u)+(i>>3)%8193-4096);
  }
  std::vector<uint64_t> out(rows*3);
  Input* a;
  uint64_t* b;
  check(cudaMalloc(&a,rows*sizeof(Input)));
  check(cudaMalloc(&b,out.size()*8));
  check(cudaMemcpy(a,in.data(),rows*sizeof(Input),cudaMemcpyHostToDevice));
  divides<<<rows/256,256>>>(a,b);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(),b,out.size()*8,cudaMemcpyDeviceToHost));
  check(cudaFree(a)); check(cudaFree(b));
  FILE* f=std::fopen("divide.bin","wbx");
  if(!f) return 5;
  emit(f,out.data(),out.size()*8);
  if(std::fclose(f)) return 6;
  constexpr size_t bytes=n*4;
  U *y,*z,*base,*diff;
  check(cudaMalloc(&y,2*bytes)); check(cudaMalloc(&z,2*bytes));
  check(cudaMalloc(&base,2*bytes)); check(cudaMalloc(&diff,8));
  std::vector<U> host(n);
  U totals[2][3]{}, first[2]{};
  for(U j=0;j<512;j++) {
    U bin=j==0?100:j<=100?j-1:j;
    trig<<<n/256,256>>>(bin,y); check(cudaGetLastError());
    paired<<<n/256,256>>>(bin,z); check(cudaGetLastError());
    if(!j) check(cudaMemcpy(base,y,2*bytes,cudaMemcpyDeviceToDevice));
    check(cudaMemset(diff,0,8));
    flags<<<dim3(n/256,2),256>>>(y,z,base,diff); check(cudaGetLastError());
    U mask[2];check(cudaMemcpy(mask,diff,8,cudaMemcpyDeviceToHost));
    for(U op=0;op<2;op++){
      if(mask[op]&4){std::fprintf(stderr,"paired differs %u %u\n",bin,op);return 7;}
      U v;check(cudaMemcpy(&v,y+op*n,4,cudaMemcpyDeviceToHost));
      if(!j) first[op]=v;
      U kind=!j?2:!(mask[op]&1)?0:!(mask[op]&2)?1:2;
      U header[]={bin,op,kind,kind==1?v-first[op]:v};emit(stdout,header,sizeof header);
      if(kind==2){
        check(cudaMemcpy(host.data(),y+op*n,bytes,cudaMemcpyDeviceToHost));
        emit(stdout,host.data(),bytes);
      }
      totals[op][kind]++;
    }
  }
  check(cudaFree(y));check(cudaFree(z));check(cudaFree(base));check(cudaFree(diff));
  for(auto& row:totals) std::fprintf(stderr,"constant %u translated %u raw %u\n",row[0],row[1],row[2]);
  return std::fflush(stdout)!=0;
}
