// SPDX-License-Identifier: Apache-2.0
// Standalone scalar reference. No emulator, CUDA or consumer headers.
// Records follow experts.rs. Input is a flat list of routes in token order,
// independent of the grouped record read by the general kernels.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int K = 768, N = 4096, rows = 1, slots = 10;
constexpr int codes = K*N/2, scales = K*N/32, plane = codes+scales;
static uint8_t records[12][2*plane];
static _Float16 x[rows][K], h[rows][slots][N];
static float y[rows][slots][K];
static uint16_t norm[K], out[rows][K];

uint64_t mix(uint64_t i) {
  uint64_t z = i + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z>>30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z>>27)) * 0x94d049bb133111ebULL;
  return z ^ (z>>31);
}

template<class T> void read(T& data) {
  if (fread(&data, sizeof data, 1, stdin)!=1) std::abort();
}
template<class T> void emit(const T& data) {
  if (fwrite(&data, sizeof data, 1, stdout)!=1) std::abort();
}

// Every half is an integer in units 2^-24. E2M1 is an integer times 1/2.
// Each half of a group rounds just once to binary32, per the CPU MMA rule.
float dot(const uint8_t* w, int r, int width, const int64_t* input, int parts) {
  static constexpr int twice[8] = {0,1,2,3,4,6,8,12};
  float s[4] = {};
  for (int g=0; g<width/32; ++g) {
    const int index = r*width/32+g;
    const uint8_t* p = w+index*16;
    int64_t acc=0;
    for (int part=0; part<2; ++part) {
      for (int j=0; j<32; ++j) {
        if (j/16!=part) continue;
        int v=(p[j/2]>>(4*(j%2)))&15;
        acc += (v<8 ? 1 : -1)*twice[v&7]*input[32*g+j];
      }
      acc = static_cast<int64_t>(static_cast<float>(acc));
    }
    int e = w[codes+index];
    assert(e>=120 && e<=123);
    s[g*parts/(width/32)] += std::ldexp(float(acc), e-127-25);
  }
  // W1 has one ordered sum. W2 uses four contiguous ranges and
  // accumulates their partial sums from the first range to the last.
  float v=0;
  for (int j=0;j<parts;++j) v+=s[j];
  return v;
}

struct Route { uint32_t expert,slot; float weight; };
static_assert(sizeof(Route)==12);
std::vector<Route> routes[rows];

void reference(int t, bool mutant) {
  int64_t a[K], hidden[N];
  for (int i=0; i<K; ++i) a[i]=std::ldexp(float(x[t][i]),24);
  for (Route q:routes[t]) {
    const uint8_t* w=records[q.expert];
    for (int i=0;i<N;++i) {
      float v=dot(w,i,K,a,1);
      float c=v>0 ? 16.0f*tanhf(v/16.0f) : 0.0f;
      h[t][q.slot][i]=static_cast<_Float16>(c*c*0.25f);
      hidden[i]=std::ldexp(float(h[t][q.slot][i]),24);
    }
    // Expert 3 owns slots 0 and 8. Reusing the first route's
    // weight in its group changes only the second route at W2.
    float gain=(mutant && q.slot==8) ? routes[t].front().weight : q.weight;
    for (int i=0;i<K;++i)
      y[t][q.slot][i]=dot(w+plane,i,N,hidden,4)*gain*4.0f;
  }
  float sum[K]={}, sq[256]={};
  for (int i=0;i<K;++i) {
    for (int s=0;s<slots;++s) sum[i]+=y[t][s][i];
    sq[i%256]+=sum[i]*sum[i];
  }
  float ms=0;
  for (int i=0;i<256;i+=32) {
    for (int step=16;step;step/=2)
      for (int j=0;j<step;++j) sq[i+j]+=sq[i+j+step];
    ms+=sq[i];
  }
  float inverse=1.f/sqrtf(ms/float(K)+1.e-5f);
  for (int i=0;i<K;++i) {
    uint32_t bits=uint32_t(norm[i])<<16;
    float gain;
    memcpy(&gain,&bits,4);
    float v=sum[i]*inverse*gain;
    assert(std::isfinite(v));
    memcpy(&bits,&v,4);
    out[t][i]=(bits+32767+((bits>>16)&1))>>16;
  }
}

int main() {
  for (int e=0;e<12;++e) {
    for (int j=0;j<2*plane;j+=8) {
      uint64_t v=mix((2*plane*e+j)/8);
      memcpy(records[e]+j,&v,8);
    }
    for (int base:{codes,plane+codes})
      for (int j=0;j<scales;++j) records[e][base+j]=120+mix(7000003*e+base+j)%4;
  }
  emit(records);
  read(norm);
  read(x);
  uint32_t count=0;
  for (int t=0;t<rows;++t) {
    uint32_t n;
    read(n);
    assert(n>=1 && n<=10);
    bool used[slots]={};
    for (unsigned j=0;j<n;++j) {
      Route r;
      read(r);
      assert(r.expert<12 && r.slot<10 && !used[r.slot] && std::isfinite(r.weight));
      used[r.slot]=true;
      routes[t].push_back(r);
      ++count;
    }
  }
  assert(count==7 && getchar()==EOF);
  for (bool mutant:{false,true}) {
    for (int t=0;t<rows;++t) reference(t,mutant);
    emit(h); emit(y); emit(out);
    // Neither general stage uses the persistent work queues.
    uint32_t queues[192];
    memset(queues,0x6d,sizeof queues);
    emit(queues);
  }
}
