using U=uint32_t;
using Buffer=std::vector<U>;
constexpr U cases=16384, width=24;
static U state=0x5ecfac7e;
static U next() {
  state^=state<<13;state^=state>>17;state^=state<<5;
  return state;
}
static U scale(int n) {if(n<0||n>254)std::exit(5);return U(n);}
static U e4(int p) {
  if(p < -9 || p > 8)std::exit(6);
  return p < -6 ? U(1)<<(p+9) : U(p+7)<<3;
}
static U bf(int p) {return scale(p+127)<<7;}
static U accum(U mode) {
  switch(mode%8){
  case 0:case 1:case 2:return 0;
  case 3:return 0x80000000u;
  case 4:return (next()&0x80000000u)|1;
  case 5:return next()&0x807fffffu;
  case 6:return next()&0x81ffffffu;
  default:return next();
  }
}
static void generate(U* x,U n,U lane){
  U* y=x+12;
  const U t=lane%4;
  if(n<4096){
    // One product of ±2^p. In the other families add ±2^(-147), which
    // distinguishes rounding each product from rounding the final sum.
    const int p=int(n%64)-192;
    const U mode=n/64;
    const bool anchor=mode&2;
    const int sc=anchor ? -153 : p;
    x[10]=scale(127+sc/2); x[11]=scale(127+sc-sc/2);
    const U neg=(mode&1)?128:0;
    if(!t){
      U a=0,b=0;
      if(p-sc>=-18&&p-sc<=16){
        a=e4((p-sc)/2)|neg; b=e4(p-sc-(p-sc)/2);
      }
      if(anchor) {
        a|=(e4(3)|((mode&4)?128:0))<<8;
        b|=e4(3)<<8;
      }
      x[0]=x[1]=a;x[4]=b;
      y[0]=y[1]=bf(p/2)|(neg<<8);
      y[4]=bf(p-p/2);
      if(anchor) {
        y[0]|=(bf(-74)|((mode&4)?0x8000:0))<<16;
        y[1]=y[0];y[4]|=bf(-73)<<16;
      }
    }
    for(U j=0;j<4;++j) x[6+j]=y[6+j]=accum(mode/8);
  } else {
    const bool sweep=n<8192;
    const int sc=sweep ? int((n-4096)%509)-254 : int(next()%92)-193;
    const U bound=254-(sc<0?-sc:sc);
    const int sa=(sc<0?0:sc)+int(next()%(bound+1));
    x[10]=scale(sa);x[11]=scale(sc+254-sa);
    if(!sweep) { x[10]=next()%48; x[11]=29+next()%128; }
    for(U j=0;j<6;++j){
      for(U k=0;k<4;++k){
        U v=next()&255;
        if((v&127)==127&&n%11)v^=1;
        if(n%7==0&&t)v=0;
        x[j]|=v<<(8*k);
      }
      for(U k=0;k<2;++k){
        U v=(next()&0x807fu)|((26+(next()%52))<<7);
        if(n%3==0)v=(next()&0x807fu)|((j<4?0u:60u+next()%80)<<7);
        if(n%7==0&&t)v=0;
        if(n%13==0)v=next()&65535;
        y[j]|=v<<(16*k);
      }
    }
    for(U j=0;j<4;++j)x[6+j]=y[6+j]=accum(sweep? (n-4096)/509 :n);
  }
}
static void save(const char* name,const Buffer& a) {
  FILE* f=fopen(name,"wb");
  if(!f||fwrite(a.data(),4,a.size(),f)!=a.size()||fclose(f))std::exit(2);
}
