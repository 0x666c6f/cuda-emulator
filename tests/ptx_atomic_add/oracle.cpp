// SPDX-License-Identifier: Apache-2.0
#include "reference.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using U = uint32_t;
static constexpr unsigned rows = 131072, cases = 14;

static U short_sum(U a, U b, unsigned index) {
  return index < 2 ? reference::add<10,5>(a, b) : reference::add<7,8>(a, b);
}

int main() {
  FILE* in = fopen("ordered.in", "rb");
  FILE* out = fopen("ordered.out", "rb");
  if (!(in && out)) return 2;
  unsigned errors[cases] = {}, altered = 0, old_errors = 0, value_errors = 0;
  unsigned ordinary = 0, rounded = 0, zeroed = 0;
  for (unsigned row = 0; row < rows; ++row) {
    U x[8];
    if (fread(x, sizeof(U), 8, in) != 8) return 2;
    for (unsigned j = 0; j < cases; ++j) {
      U got[8], expected[8] = {0x75757575u,0x76767676u,0x77777777u,0x78787878u};
      if (fread(got, sizeof(U), 8, out) != 8) return 2;
      memcpy(expected + 4, x, 16);
      if (j < 6) {
        const unsigned n = j < 3 ? 2 : 4;
        for (unsigned k = 0; k < n; ++k) {
          const U a = x[k], b = x[k + 4];
          expected[k] = a;
          expected[k + 4] = reference::add<23,8,true>(a, b);
          if (j == 3) {
            altered += expected[k + 4] != reference::add<23,8>(a, b);
            ordinary += (a & 0x7fffffffu) < 0x7f800000u;
            zeroed += (expected[k + 4] & 0x7fffffffu) == 0;
          }
        }
      } else {
        const unsigned type = (j - 6) % 4;
        for (unsigned k = 0; k <= (type & 1); ++k) {
          const U a = (x[0] >> (16 * k)) & 65535u, b = (x[4] >> (16 * k)) & 65535u;
          const U mask = 65535u << (16 * k);
          expected[0] = (expected[0] & ~mask) | (a << (16 * k));
          const U result = short_sum(a,b,type);
          expected[4] = (expected[4] & ~mask) | (result << (16 * k));
          rounded += result != a && result != b;
        }
      }
      for (U k = 0; k < 8; ++k) if (expected[k] != got[k]) {
        if (errors[j]++ < 2)
          printf("%u row %u col %u for %08x %08x expected %08x got %08x\n",j,row,k,x[k%4],x[k%4+4],expected[k],got[k]);
        if (k < 4) ++old_errors;
        else ++value_errors;
      }
    }
  }
  if (getc(in) != EOF || getc(out) != EOF) return 2;
  for (U j = 0; j < cases; ++j) printf("%s%u", j ? " " : "per case errors ",errors[j]);
  printf("\n%u records, return errors %u and data errors %u, wrong global FTZ %u\n",rows * cases,old_errors,value_errors,altered);
  printf("binary32 finite %u zeros %u, distinct short results %u\n", ordinary, zeroed, rounded);
  return old_errors || value_errors || !altered;
}
