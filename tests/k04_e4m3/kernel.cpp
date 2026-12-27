// Sparkplug's unchanged k04_fp8.cu. -DCONVERT replaces its E4M3 conversion, -DFILL its zero-filling copy, and nothing
// else: the block-scaled mma stays PTX or __trap.
#define SPK_L2HINT_K03 0
#define SPARKPLUG_EMU_INT_AS_FLOAT
#define SPARKPLUG_EMU_TRAP
#include "cuda_emu.h" // adapters/sparkplug
#include "launch_ex.h"

#include "fp8.cuh"
#ifdef CONVERT
#include "e4m3_pack.h"
namespace fp8 {
inline uint32_t pack_e4m3_cpu(float lo, float hi) { return k04_e4m3::pack(lo, hi); }
} // namespace fp8
#define pack_e4m3 pack_e4m3_cpu
#endif
#ifdef FILL
// `cp.async.cg.shared.global [dst], [src], 16, n` copies n bytes and fills the rest with zeros. For the two sizes that
// k_fp8_gemm has that is a whole copy, of the source or of zeros; it lands at the wait like any other.
inline void copy_or_zeros(void* dst, const void* src, uint32_t n) {
  alignas(16) static const uint8_t zeros[16] = {};
  if (n != 0u && n != 16u) emu::stop("a zero-filling copy of a part");
  emu::copy_async(dst, n ? src : zeros, 16u);
}
#define cp_async16z copy_or_zeros
#endif

namespace {
alignas(128) thread_local uint8_t smem[128u << 10];
}

#include "k04_fp8.cu"

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

// kernel quant|call K ROWS BLOCKS < x > q: `quant` launches k_fp8_quant alone. `call` runs spk_linear_fp8 on
// synthetic weights in a child, which has to stop. The operands and the outputs are shared with it.
int main(int argc, char** argv) {
  if (argc != 5) return 3;
  const bool call = !strcmp(argv[1], "call");
  const uint32_t k = atoi(argv[2]), rows = atoi(argv[3]), blocks = atoi(argv[4]), n = 1024;
  constexpr size_t kGuard = 64;
  const size_t xb = (size_t)rows * k * 2u, qb = rows * fp8::act_stride(k), yb = (size_t)rows * n * 2u;
  uint8_t* x = (uint8_t*)aligned_alloc(64, (xb + 63u) / 64u * 64u);
  if (fread(x, 1, xb, stdin) != xb) return 3;
  uint8_t* all = (uint8_t*)mmap(nullptr, 3u * kGuard + qb + yb, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (all == MAP_FAILED) return 3;
  memset(all, 0xA5, 3u * kGuard + qb + yb);
  uint8_t *q = all + kGuard, *y = q + qb + kGuard; // act_stride is a multiple of 16
  const std::vector<uint8_t> before(x, x + xb);
  emu::shared_region(smem, sizeof smem);
  if (!call) {
    QuantP p;
    p.x = (const uint32_t*)x, p.q = q, p.rows = rows, p.words = k / 2u;
    emu::launch(nullptr, k_fp8_quant, blocks, kQuantThreads, 0, p);
  } else {
    const pid_t child = fork();
    if (child == 0) {
      SpkRt* rt = emu::runtime(48);
      SpkLinearArgs a = {};
      const uint32_t stride = k / 32u * 528u;
      std::vector<uint64_t> w(n / 16u * (size_t)stride / 8u, 0x3838383838383838ull);
      rt->fp8_q = q, rt->fp8_bytes = qb;
      a.w.dev = w.data(), a.w.bytes = w.size() * 8u, a.w.format = SPK_FMT_MXFP8_T16, a.w.n = n, a.w.k = k, a.w.stride_bytes = stride;
      a.x = (const uint16_t*)x, a.y = y, a.rows = rows, a.epilogue = SPK_EPI_NONE, a.row_sel = SPK_ROWS_ALL, a.reserved = SPK_LINEAR_FP8;
      emu::weights(a.w.dev, a.w.bytes);
      if (!spk_linear_fp8_takes(&a)) _exit(4);
      const SpkStatus st = spk_linear_fp8(rt, &a);
      fprintf(stderr, "went on, status %d\n", (int)st);
      _exit(2);
    }
    int status = 0;
    if (child < 0 || waitpid(child, &status, 0) != child || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) return 5;
  }
  bool clean = !memcmp(x, before.data(), xb);
  for (size_t i = 0; i < 3u * kGuard + qb + yb; i++)
    if ((i < kGuard || i >= kGuard + qb) && all[i] != 0xA5) clean = false;
  if (!clean) return 6; // the activations, a guard or an output changed
  return fwrite(q, 1, qb, stdout) == qb ? 0 : 3;
}
