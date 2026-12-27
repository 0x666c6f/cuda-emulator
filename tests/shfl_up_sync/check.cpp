/* check.cpp: __shfl_up_sync in two blocks of two warps. verify.py builds it, and knows what it has to write.
 *
 *   check values SEED   what every thread received, as raw words
 *   check own           the same where the lanes' offsets differ above their low five bits only
 *   check REFUSAL       a call that has to stop the process */
#include <string>

#include "api.h"
#include "cuda_builtins.h"

#ifdef REFUSED_TYPE
REFUSED_TYPE refused(REFUSED_TYPE v) { return __shfl_up_sync(0xFFFFFFFFu, v, 1); }
#endif

namespace {

constexpr uint32_t kBlocks = 2, kThreads = 64, kFar = 72;
/* 32 to 95, and offsets that are negative or have only high bits. */
constexpr int kOther[] = {-1, -31, -32, -2147483647 - 1, 2147483647, 256, 65537, 1 << 30};
int far(uint32_t i) { return i < 64 ? (int)(32 + i) : kOther[i - 64]; }
alignas(128) uint8_t region[4096]; /* the guard only: the kernels have no shared memory */
uint32_t moved[3][32][kBlocks][kThreads]; /* int, unsigned, float; offset */
uint32_t summed[kBlocks][kThreads];
uint32_t moved_far[3][kFar][kBlocks][kThreads];
uint32_t received[32];

/* Words that no numeric conversion keeps: large integers; signaling NaNs and negative subnormals. */
uint32_t word(uint32_t t) { return (t + 1) * 0x9E3779B1u; }
uint32_t float_word(uint32_t t) { return t & 1 ? 0x80000001u + t : 0x7F800001u + t; }

void move(uint32_t (*to)[kBlocks][kThreads], uint32_t row, uint32_t rows, int o) {
  const uint32_t b = blockIdx.x, tid = threadIdx.x, t = kThreads * b + tid;
  to[row][b][tid] = (uint32_t)__shfl_up_sync(0xFFFFFFFFu, (int)word(t), o);
  to[rows + row][b][tid] = __shfl_up_sync(0xFFFFFFFFu, word(t), o);
  to[2 * rows + row][b][tid] = __float_as_uint(__shfl_up_sync(0xFFFFFFFFu, __uint_as_float(float_word(t)), o));
}
void k_move() {
  for (uint32_t o = 0; o < 32; o++) move(moved[0], o, 32, (int)o);
}
void k_far() {
  for (uint32_t i = 0; i < kFar; i++) move(moved_far[0], i, kFar, far(i));
}

/* The running sum of l2_sparse_w2.cu, lines 126 to 129. */
void k_sum() {
  const uint32_t tid = threadIdx.x, lane = tid % 32;
  uint32_t sum = word(kThreads * blockIdx.x + tid);
  for (uint32_t o = 1; o < 32u; o <<= 1) {
    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, sum, o);
    if (lane >= o) sum += v;
  }
  summed[blockIdx.x][tid] = sum;
}

void k_refuse(const std::string& what) {
  const uint32_t lane = threadIdx.x % 32;
  if (what == "part") __shfl_up_sync(0x7FFFFFFFu, lane, 1);
  if (what == "half" && lane < 16) __shfl_up_sync(0x0000FFFFu, lane, 1);
  if (what == "disagree") __shfl_up_sync(0xFFFFFFFFu, lane, lane == 7 ? 2 : 1);
  if (what == "disagree far") __shfl_up_sync(0xFFFFFFFFu, lane, lane == 7 ? 34 : 33);
  if (what == "absent" && lane != 5) __shfl_up_sync(0xFFFFFFFFu, lane, 1);
  if (what == "mixed") lane < 16 ? __shfl_up_sync(0xFFFFFFFFu, lane, 1) : __shfl_xor_sync(0xFFFFFFFFu, lane, 1);
  if (what == "xor") __shfl_xor_sync(0xFFFFFFFFu, lane, 32);
}

bool write(const void* p, size_t bytes) { return fwrite(p, bytes, 1, stdout) == 1; }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 3;
  const std::string mode = argv[1];
  emu::require_build();
  emu::shared_region(region, sizeof region);
  if (mode == "values" && argc == 3) {
    emu::B.rng = strtoull(argv[2], nullptr, 10);
    emu::run_grid(kBlocks, kThreads, 0, k_move);
    emu::run_grid(kBlocks, kThreads, 0, k_sum);
    emu::run_grid(kBlocks, kThreads, 0, k_far);
    const bool wrote = write(moved, sizeof moved) && write(summed, sizeof summed) && write(moved_far, sizeof moved_far);
    return wrote && fflush(stdout) == 0 ? 0 : 3;
  }
  if (argc != 2) return 3;
  if (mode == "own") {
    emu::run_grid(1, 32, 0, [] { received[threadIdx.x] = __shfl_up_sync(0xFFFFFFFFu, word(threadIdx.x), 32 * threadIdx.x + 1); });
    return write(received, sizeof received) && fflush(stdout) == 0 ? 0 : 3;
  }
  emu::run_grid(1, 32, 0, [&] { k_refuse(mode); });
  return 0;
}
