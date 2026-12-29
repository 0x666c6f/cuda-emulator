// One kernel with the cases of PART. Two words of output for a case and thread: the result, and a flag or the word of memory that is left.
__global__ void KERNEL(const word_t* input, word_t* output, word_t* cells) {
  __shared__ word_t together[128];
  const int threads = gridDim.x * blockDim.x, thread = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const word_t* in = input + 4 * thread;
  const word_t common = input[4 * (thread - lane) + 2];
  const size_t origin = __cvta_generic_to_shared(static_cast<const void*>(together));
  (void)common, (void)origin, (void)warp, (void)cells;
#include "cases.inc"
}
