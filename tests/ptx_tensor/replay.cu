// SPDX-License-Identifier: Apache-2.0
// The kernels that a GB10 ran for tests/mma_forms and tests/mma_rows, asm statement by asm statement, through tools/inline_ptx.py. kernels.inc is what their forms.py writes
// for nvcc. Reads the same lines as their check programs and writes the same words. With ROWS the row instructions, else the matrix products.
// Arguments with ROWS: `near` gives each lane without a row a place of its own among the rows, `store` lets such lanes also store there.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cases.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"

alignas(64) static unsigned char shared[1 << 14];
template <class T, int N>
static void take(T (&to)[N], const uint32_t* from) { memcpy(to, from, sizeof to); }

#ifdef ROWS
static uint32_t writes_from = 32;  // the first lane that stores where it gives no row
#define KERNEL(N, INSTRUCTION)                                                                            \
  static void kernel_##N(const cases::Case* all, cases::Result* results) {                                \
    const cases::Case& in = all[blockIdx.x];                                                              \
    cases::Result& out = results[blockIdx.x];                                                             \
    for (unsigned i = threadIdx.x; i < cases::kBytes / 4; i += 32) memcpy(shared + 4 * i, in.shared + 4 * i, 4); \
    __syncwarp();                                                                                         \
    void* p = shared + in.offset[threadIdx.x];                                                            \
    (void)p;                                                                                              \
    uint32_t r[4];                                                                                        \
    for (int i = 0; i < 4; i++) r[i] = in.r[threadIdx.x][i];                                              \
    INSTRUCTION;                                                                                          \
    if (threadIdx.x >= writes_from) memcpy(p, r, 16);                                                     \
    __syncwarp();                                                                                         \
    for (int i = 0; i < 4; i++) out.r[threadIdx.x][i] = r[i];                                             \
    for (unsigned i = threadIdx.x; i < cases::kBytes / 4; i += 32) memcpy(out.shared + 4 * i, shared + 4 * i, 4); \
  }                                                                                                       \
  static void launch_##N(const cases::Case* in, cases::Result* out) {                                     \
    emu::run_grid({cases::kCases, 1, 1}, {32, 1, 1}, cases::kBytes, [&] { kernel_##N(in, out); });        \
  }
#include "kernels.inc"

// The lanes from `first` on give no row. Each gets a multiple of the rows' distance that no lane before it has.
static void near(cases::Case& c, uint32_t first, uint32_t step) {
  for (uint32_t i = first, place = 0; i < 32; i++, place++) {
    for (uint32_t k = 0; k < first; k++)
      if (c.offset[k] == step * place) place++, k = uint32_t(-1);
    c.offset[i] = step * place;
  }
}

int main(int argc, char** argv) {
  const bool stores = argc > 1 && !strcmp(argv[1], "store"), nearby = stores || (argc > 1 && !strcmp(argv[1], "near"));
  if (argc > 2 || (argc > 1 && !nearby)) return 2;
  emu::shared_region(shared, sizeof shared);
  std::vector<cases::Case> in(cases::kCases);
  std::vector<cases::Result> out(cases::kCases);
  for (const Entry& e : kEntries) {
    const emu::mma::Rows f = emu::mma::rows(e.name);
    const uint32_t first = uint32_t(f.addresses());
    writes_from = stores && f.what == emu::mma::Rows::store ? first : 32;
    for (uint32_t i = 0; i < cases::kCases; i++) {
      cases::make(f, i, 0, in[i]);
      if (nearby && f.what != emu::mma::Rows::move) near(in[i], first, uint32_t(f.bytes()) * (1 + i % 3));
    }
    e.launch(in.data(), out.data());
    fwrite(out.data(), sizeof out[0], out.size(), stdout);
  }
}
#else
struct Out {
  uint32_t d[8];
};
typedef void (*Launch)(uint32_t blocks, const cases::Lane* in, Out* out);
#define KERNEL(N)                                                                      \
  static void kernel_##N(const cases::Lane* all, Out* out_all);                        \
  static void launch_##N(uint32_t blocks, const cases::Lane* in, Out* out) {           \
    emu::run_grid({blocks, 1, 1}, {256, 1, 1}, 0, [&] { kernel_##N(in, out); });       \
  }                                                                                    \
  static void kernel_##N(const cases::Lane* all, Out* out_all)
#define REGISTERS(D, ND, A, NA, NB, C, NC)                     \
  const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x; \
  const cases::Lane& in = all[lane];                           \
  D d[ND];                                                     \
  A a[NA], b[NB];                                              \
  C c[NC];                                                     \
  take(a, in.a), take(b, in.b), take(c, in.c);
#define RESULT memcpy(out_all[lane].d, d, sizeof d);
#include "kernels.inc"

int main() {
  emu::shared_region(shared, sizeof shared);
  char name[256];
  unsigned selector, first, count;
  unsigned long long seed;
  while (scanf("%255s %u %u %u %llu", name, &selector, &first, &count, &seed) == 5) {
    const Entry* e = nullptr;
    for (const Entry& x : kEntries)
      if (!strcmp(x.name, name) && x.selector == selector) e = &x;
    if (!e || count % 8) return fprintf(stderr, "no kernel for %s %u %u\n", name, selector, count), 1;
    const emu::mma::Form f = emu::mma::form(name);
    std::vector<cases::Lane> in(size_t(count) * 32);
    std::vector<Out> out(in.size());
    for (uint32_t c = 0; c < count; c++) cases::make(name, f, selector, first + c, seed, &in[size_t(c) * 32]);
    e->launch(count / 8, in.data(), out.data());
    for (const Out& o : out) fwrite(o.d, 4, size_t(f.d_words()), stdout);
  }
}
#endif
