#include "pair.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
static void check(cudaError_t v) {
  if(v!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(v)); std::exit(5); }
}
#endif
int main() {
  constexpr unsigned count=65536;
  static_assert(sizeof(float2)==8);
  std::vector<float2> input(3*count),output(12*count);
  if(std::fread(input.data(),8,input.size(),stdin)!=input.size() || std::getc(stdin)!=EOF || std::ferror(stdin)) return 2;
#ifdef __CUDACC__
  int n;
  check(cudaGetDeviceCount(&n));
  if(n!=1) return 3;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p,0));
  if(!std::strstr(p.name,"GB10") || p.major!=12 || p.minor!=1) return 4;
  std::fprintf(stderr,"GB10 sm_%d%d runtime=%d\n",p.major,p.minor,CUDART_VERSION);
  float2 *a,*b;
  check(cudaMalloc(&a,8*input.size()));
  check(cudaMalloc(&b,8*output.size()));
  check(cudaMemcpy(a,input.data(),8*input.size(),cudaMemcpyHostToDevice));
  check(cudaMemset(b,0xa5,8*output.size()));
  pairs<<<count/128,128>>>(a,b);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(output.data(),b,8*output.size(),cudaMemcpyDeviceToHost));
  check(cudaFree(b));
  check(cudaFree(a));
#else
  for(unsigned i=0;i<count;++i) pairs(input.data(),output.data(),i);
#endif
  return std::fwrite(output.data(),8,output.size(),stdout)!=output.size() || std::fflush(stdout);
}
