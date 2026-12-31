// SPDX-License-Identifier: Apache-2.0
// Standalone W25 CPU replay, two experts, top 1, W1 1024x256, W2 256x1024.
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "api.h"
#include "cuda_builtins.h"
#include "w25.h"

namespace {
using U = uint32_t;
using H = uint16_t;
using Mode = emu::w25::Rounding;
alignas(128) unsigned char data[298336];
alignas(128) U guard[1024];
H hidden[5][1024];
float y[5][256], partial[4][16][8], result[5][1024];

// Use only the recorded EX2 and RCP operands. A new operand requires a measurement.
struct Record { U op, input, output; };
static_assert(sizeof(Record) == 12);
Record table[6133];
float measured(float x, unsigned op) {
  U input;
  memcpy(&input, &x, 4);
  size_t lo = 0, hi = 6133;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    const auto& r = table[mid];
    if (r.op < op || (r.op == op && r.input < input)) lo = mid + 1;
    else hi = mid;
  }
  if (lo == 6133 || table[lo].op != op || table[lo].input != input)
    emu::stop("unrecorded W25 activation operand");
  memcpy(&x, &table[lo].output, 4);
  return x;
}

// Instruction sequence for the two finite synthetic cases, outside the group helper.
float activation(float a) {
  const float x = fabsf(a);
  if (x < 0.6f) {
    const float t = x * x;
    float p = emu::fma_rn(t, 0x1.01e104p-6f, -0.052303962409496307373f);
    p = emu::fma_rn(t, p, 0.1331529766321182251f);
    p = emu::fma_rn(t, p, -0.33332768082618713379f);
    return emu::fma_rn(t * p, a, a);
  }
  if (x >= 9.010913848876953125f) return copysignf(1, a);
  const float z = measured(x * 2.8853900432586669922f, 0);
  return copysignf(emu::fma_rn(-2, measured(z + 1, 1), 1), a);
}

template<class T> T get(int at) {
  T t;
  if (at < 0 || size_t(at) + sizeof(T) > sizeof data) emu::stop("input bounds");
  memcpy(&t, data + at, sizeof t);
  return t;
}
U index_at(int i) { return get<U>(297472 + 4*i); }

template<Mode mode>
void stage(int expert, int first, int count, bool second) {
  const int parts = second ? 4 : 1, width = second ? 1024 : 256;
  const int rows = second ? 256 : 1024, base = 147456*expert + (second ? 73728 : 0);
  emu::run_grid(rows/16, 32*parts, 0, [=] {
    const int t = threadIdx.x, row = (t%32)/4, col = (t%4)*2;
    const int block = 16*blockIdx.x, start = 4*(t/32);
    float total[4]{};
    for (int g = start; g < start+4; ++g) {
      U codes[2][4], act[4][2]{};
      H scales[2];
      for (int l = 0; l < 2; ++l) {
        const int group = (block+row+8*l)*(width/64)+g;
        scales[l] = get<H>(base+65536+group*2);
        for (int k = 0; k < 4; ++k) {
          codes[l][k] = get<U>(base+16*group+4*k);
          if (row >= count) continue;
          const int token = index_at(7+first+row), j = 64*g+16*k+8*l+col;
          if (second) memcpy(&act[k][l], &hidden[token][j], 4);
          else act[k][l] = get<U>(294912+512*token+2*j);
        }
      }
      emu::w25::group<mode>(total, codes, scales, act);
    }
    for (int j=0; j<4; ++j) partial[t/32][row+8*(j/2)][col+j%2] = total[j];
    __syncthreads();
    for (int i=t; i<count*16; i+=32*parts) {
      const int token = index_at(7+first+i/16), o = block+i%16;
      float v=0;
      for (int q=0;q<parts;++q) v += partial[q][i%16][i/16];
      if (second) y[token][o] = v * get<float>(297472+4*(145+first+i/16)) * 4.0f;
      else {
        const float h = fmaxf(0, 2.5f*activation(__fdiv_rn(v, 2.5f)));
        result[token][o] = h*h*0.25f;
      }
    }
  });
}
template<Mode mode> void replay() {
  memset(hidden,0xe7,sizeof hidden);
  memset(y,0,sizeof y);
  const uint64_t signs = get<uint64_t>(298328);
  bool seen[5]{};
  const int groups=index_at(0);
  if (groups<1 || groups>2) emu::stop("groups");
  int first=0;
  for (int g=0;g<groups;++g) {
    const int e=index_at(1+g), count=index_at(4+g);
    if (e<0 || e>1 || count<1 || count>5-first) emu::stop("expert");
    for (int i=first;i<first+count;++i) {
      U token=index_at(7+i);
      if (token>=5 || seen[token] || index_at(76+i)!=0) emu::stop("route");
      seen[token]=true;
    }
    stage<mode>(e,first,count,false);
    for (int i=first;i<first+count;++i) {
      int token=index_at(7+i);
      for (int j=0;j<1024;++j) {
        float a=0;
        for (int k=0;k<64;++k) {
          float term=result[token][(j/64)*64+k];
          a += (((signs>>k)^__builtin_parity(k&j))&1) ? -term : term;
        }
        hidden[token][j] = emu::half_rn(a*0.125f);
      }
    }
    stage<mode>(e,first,count,true);
    first+=count;
  }
  if (fwrite(hidden,sizeof hidden,1,stdout)!=1 || fwrite(y,sizeof y,1,stdout)!=1) emu::stop("output");
}
} // namespace
int main(int argc, char** argv) {
  const bool separate_default = argc == 2 && strcmp(argv[1], "--separate-default") == 0;
  if (argc != 1 && !separate_default) return 2;
  emu::require_build();
  emu::shared_region(guard,sizeof guard);
  if (fread(table, sizeof table, 1, stdin) != 1) return 1;
  if (fread(data,sizeof data,1,stdin)!=1 || getchar()!=EOF) return 1;
  if (separate_default) replay<Mode::separate>();
  else replay<Mode::fused>();
  replay<Mode::separate>();
  return fflush(stdout)!=0;
}
