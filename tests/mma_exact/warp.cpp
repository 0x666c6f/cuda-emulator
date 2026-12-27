#include "api.h"
#include "mma_exact.h"
#include "cuda_builtins.h"

// Native uint32_t stream. Each record carries the instruction and 32 sets
// of C[4], A[4], B[2]. Return D[4] in lane order, with no numerical conversion.
int main() {
  emu::require_build();
  uint8_t shared[4096];
  emu::shared_region(shared, sizeof shared);
  uint32_t op, in[32][10], out[32][4];
  while (fread(&op, sizeof op, 1, stdin)) {
    if (op > 4 || fread(in, sizeof in, 1, stdin) != 1) return 2;
    emu::run_grid(dim3(1), dim3(32), 0, [&] {
      const auto t = threadIdx.x;
      float c[4];
      memcpy(c, in[t], 16);
      const uint32_t *a = in[t] + 4, *b = in[t] + 8;
      if (op == 0) emu::mma_exact::fp16(c, a, b);
      else if (op == 1 || (op == 4 && t == 0)) emu::mma_exact::mma_bf16(c, a, b[0], b[1]);
      else if (op == 3) emu::mma_fp16(c, a, b);
      else emu::mma_exact::mma_bf16_acc(c, a, b[0], b[1]);
      memcpy(out[t], c, 16);
    });
    if (fwrite(out, sizeof out, 1, stdout) != 1) return 3;
  }
  return ferror(stdin) ? 2 : 0;
}
