// SPDX-License-Identifier: Apache-2.0
// What a GPU gives each lane for ldmatrix with two and four matrices, three __reduce_*_sync and the matches, against rules written here. Nothing of the emulator is in this file.
#include <cstdio>
#include <cstdint>
__global__ void k(uint32_t* o) {
  __shared__ __align__(16) uint32_t s[32 * 4];
  const uint32_t t = threadIdx.x;
  for (uint32_t w = 0; w < 4; w++) s[4 * t + w] = 4 * t + w;
  __syncthreads();
  uint32_t a, b, c[4];
  const uint32_t p = (uint32_t)__cvta_generic_to_shared(t < 16 ? s + 4 * t : s + 4 * 31);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(p));
  const uint32_t q = (uint32_t)__cvta_generic_to_shared(s + 4 * t);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(q));
  o[t] = a, o[32 + t] = b;
  for (int i = 0; i < 4; i++) o[64 + 32 * i + t] = c[i];
  const uint32_t m = t % 3 ? 0xB6DB6DB6u : 0x49249249u, v = t * 0x9E3779B1u;
  o[192 + t] = __reduce_add_sync(m, v), o[224 + t] = (uint32_t)__reduce_min_sync(m, (int)v), o[256 + t] = __reduce_xor_sync(m, v);
  int pred;
  o[288 + t] = __match_any_sync(m, t % 5), o[320 + t] = __match_all_sync(m, t % 3 != 0, &pred), o[352 + t] = pred, o[384 + t] = __match_any_sync(0xFFFFFFFFu, t % 2 ? -0.0f : 0.0f);
}
int main() {
  uint32_t *d, h[416]; if (cudaMalloc(&d, sizeof h)) return 2;
  k<<<1, 32>>>(d); if (cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost)) return 3;
  int bad = 0; auto is = [&](int i, uint32_t want, const char* n) { if (h[i] != want) printf("%s %d: GPU %08x, by the rule %08x\n", n, i % 32, h[i], want), bad++; };
  for (uint32_t t = 0; t < 32; t++) {
    is(t, 4 * (t / 4) + t % 4, "x2 first"), is(32 + t, 4 * (8 + t / 4) + t % 4, "x2 second");
    for (uint32_t i = 0; i < 4; i++) is(64 + 32 * i + t, 4 * (8 * i + t / 4) + t % 4, "x4");
    uint32_t add = 0, x = 0, any = 0; int32_t least = INT32_MAX; const uint32_t m = t % 3 ? 0xB6DB6DB6u : 0x49249249u;
    for (uint32_t u = 0; u < 32; u++) if (m >> u & 1) { const uint32_t v = u * 0x9E3779B1u; add += v, x ^= v, least = (int32_t)v < least ? (int32_t)v : least, any |= (uint32_t)(u % 5 == t % 5) << u; }
    is(192 + t, add, "add"), is(224 + t, least, "min int"), is(256 + t, x, "xor"), is(288 + t, any, "match any"), is(320 + t, m, "match all"), is(352 + t, 1, "pred"), is(384 + t, t % 2 ? 0xAAAAAAAAu : 0x55555555u, "zeros");
  }
  printf("%d of 416 words are not by the rule\n", bad); return bad != 0;
}
