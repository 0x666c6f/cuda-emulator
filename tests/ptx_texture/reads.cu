// SPDX-License-Identifier: Apache-2.0
// The cases of tests/texture, read by tex and tld4 as inline PTX. The same source runs on a GB10 with nvcc and through tools/inline_ptx.py. make.py writes reads.inc.
// reads OUT [FIRST LAST]
#ifndef CUDA_EMU_ENABLE_TEXTURES
#define CUDA_EMU_ENABLE_TEXTURES
#endif
#include "../ptx_bulk/common.h"

#ifndef __CUDACC__
#define LAUNCH(call, n) Nothing{}
#endif
struct Nothing {
  template <class... A>
  void operator()(A...) const {}
};
#define main main_of_the_cpp_test  // its textures are used here, and not its program
#include "../texture/capture.cu"
#undef main

#include "reads.inc"
constexpr int kWays = 7;

template <int WAY>
__global__ void reads(cudaTextureObject_t t, const Query* q, unsigned* out, int op, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) read<WAY>(op, t, q[i], out + 4 * i);
}

int main(int argc, char** argv) {
  FILE* const f = argc > 1 ? fopen(argv[1], "wb") : nullptr;
  if (!f) return 2;
  const int first = argc > 3 ? atoi(argv[2]) : 0, last = argc > 3 ? atoi(argv[3]) : 900;
  for (int number = first; number < last; ++number) {
    const Case c = make_case(number);
    Object o = make(c, number);
    if (!o.error && !c.types) {
      const U n = U(c.queries.size());
      Gpu<Query> q(c.queries);
      Gpu<unsigned> out(4 * n);
      void (*const kernels[kWays])(cudaTextureObject_t, const Query*, unsigned*, int, int) = {reads<0>, reads<1>, reads<2>, reads<3>, reads<4>, reads<5>, reads<6>};
      for (auto* const kernel : kernels) {
        launch((n + 127) / 128, 128, 1, 64, kernel, o.id, (const Query*)q.p, out.p, c.op, int(n));
        save(f, out.back());
      }
    }
    release(o, number);
  }
  return fclose(f) ? 5 : 0;
}
