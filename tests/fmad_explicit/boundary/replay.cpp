#include "cuda_bf16.h"
#include <cstdio>
#include <cstring>

template <class Pair>
int replay() {
  uint16_t in[6];
  for (;;) {
    const auto count = std::fread(in, 1, sizeof in, stdin);
    if (!count) break;
    if (count != sizeof in) return 2;
    const Pair a{{in[0]}, {in[3]}}, b{{in[1]}, {in[4]}}, c{{in[2]}, {in[5]}};
    [[maybe_unused]] const auto sx = __hadd_rn(__hmul_rn(a.x, b.x), c.x);
    [[maybe_unused]] const auto sy = __hadd_rn(__hmul_rn(a.y, b.y), c.y);
    [[maybe_unused]] const auto sp = __hadd2_rn(__hmul2_rn(a, b), c);
    [[maybe_unused]] const auto fx = __hfma(a.x, b.x, c.x);
    [[maybe_unused]] const auto fy = __hfma(a.y, b.y, c.y);
    [[maybe_unused]] const auto fp = __hfma2(a, b, c);
#ifdef INJECT_SPLIT
    const uint16_t out[] = {sx.code, sy.code, sp.x.code, sp.y.code, sx.code, sy.code, sp.x.code, sp.y.code};
#elif defined(INJECT_FUSED)
    const uint16_t out[] = {fx.code, fy.code, fp.x.code, fp.y.code, fx.code, fy.code, fp.x.code, fp.y.code};
#else
    const uint16_t out[] = {fx.code, fy.code, fp.x.code, fp.y.code, sx.code, sy.code, sp.x.code, sp.y.code};
#endif
    if (std::fwrite(out, sizeof out, 1, stdout) != 1) return 3;
  }
  return std::ferror(stdin) || std::fflush(stdout) == EOF;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (std::strcmp(argv[1], "fp16") == 0) return replay<half2>();
  if (std::strcmp(argv[1], "bf16") == 0) return replay<__nv_bfloat162>();
  return 2;
}
