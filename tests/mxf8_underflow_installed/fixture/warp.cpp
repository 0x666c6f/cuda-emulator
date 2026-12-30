#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include "generate.h"
#include "api.h"
#include "cuda_builtins.h"
#include "mma_gb10.h"
int main(){
 Buffer in(cases*32*width),out(cases*32*8,0xdeadbeef);
 for(U i=0;i<cases*32;++i)generate(in.data()+i*width,i/32,i%32);
 alignas(128) static thread_local U storage[4096];
 emu::require_build(); emu::shared_region(storage,sizeof storage);
 emu::run_grid(cases,32,0,[&]{
   U i=blockIdx.x*32+threadIdx.x;
   for(int f=0;f<2;++f) {
    auto x=in.data()+i*width+12*f;
    float c[4];
    memcpy(c,x+6,sizeof c);
    if(f) emu::mma_gb10::bf16(c,x,x+4);
    else emu::mma_gb10::e4m3(c,x,x+4,x[10],x[11]);
    memcpy(out.data()+i*8+4*f,c,sizeof c);
   }
 });
 save("warp.out",out);
}
