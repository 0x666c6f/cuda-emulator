#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include "generate.h"
#include "tensor_sum.h"
using namespace emu;
template<bool scaled>
static void tile(const U *in, U *out){
  constexpr int pack=scaled?4:2, k=pack*8;
  tensor::Factor a[16][k],b[8][k];
  for(int l=0;l<32;++l){
    for(int r=0;r<6;++r) for(int j=0;j<pack;++j){
      U w=in[l*width+r]>>(j*32/pack);
      auto v=scaled?tensor::factor_e4m3(w&255u):tensor::factor<8,7>(w&65535u);
      int idx=(l%4)*pack+j;
      if(r<4)a[l/4+8*(r%2)][idx+(r/2)*4*pack]=v;
      else b[l/4][idx+(r-4)*4*pack]=v;
    }
  }
  for(int l=0;l<32;++l)for(int j=0;j<4;++j){
    const int row=l/4+8*(j/2), col=2*(l%4)+j%2;
    const int sa=in[(4*(row%8)+row/8)*width+10]&255, sb=in[(4*col)*width+11]&255;
    float c=bits<float>(in[l*width+6+j]);
    out[l*8+j]=scaled&&(sa==255||sb==255)?kNan:bits<U>(tensor::add_any<scaled?3:7,k>(c,a[row],b[col],scaled?sa+sb-254:0));
  }
}
int main(){
 Buffer in(cases*32*width),out(cases*32*8,0xdeadbeef);
 for(U i=0;i<cases*32;++i)generate(in.data()+i*width,i/32,i%32);
 for(U i=0;i<cases;++i){
   const auto x=in.data()+i*32*width;
   auto d=out.data()+i*32*8;
   tile<true>(x,d);tile<false>(x+12,d+4);
 }
 save("replay.in",in);
 save("scalar.out",out);
}
