// The kernel with the cases of clusters.inc. first: the threads of the launches before this one. all: those of all launches.
#define BARRIER() __cluster_barrier_arrive(), __cluster_barrier_wait()
#define MAP(i, R, ...)                                  \
  {                                                     \
    words[here] = in[0] ^ (i);                          \
    BARRIER();                                          \
    TYPED(R, __VA_ARGS__);                              \
    PUT(i, 0, *static_cast<const word_t*>(r));          \
    BARRIER();                                          \
  }
#define CAST(i, R, ...)                                                                           \
  {                                                                                               \
    TYPED(R, __VA_ARGS__);                                                                        \
    PUT(i, 0, word(r.x - __cluster_map_shared_multicast(static_cast<const void*>(words), mask).x)); \
    PUT(i, 1, word(r.y));                                                                         \
  }
// Each thread writes a word, the blocks meet, and it reads the one that the same thread of the next block wrote.
#define MEET(i, before, after)      \
  {                                 \
    words[here] = in[0] ^ (i);      \
    before;                         \
    after;                          \
    PUT(i, 0, next[here]);          \
    BARRIER();                      \
  }
#define ARRIVE(i, R, ...) MEET(i, __VA_ARGS__, __cluster_barrier_wait())
#define WAIT(i, R, ...) MEET(i, __cluster_barrier_arrive(), __VA_ARGS__)
#define RELAXED(i, R, ...) MEET(i, (__threadfence_cluster(), __VA_ARGS__), (__cluster_barrier_wait(), __threadfence_cluster()))

__global__ void clusters(const word_t* input, word_t* output, int first, int all) {
  __shared__ word_t words[128];
  const int threads = all, here = threadIdx.x, thread = first + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * blockDim.x + here;
  const word_t* in = input + 4 * thread;
  const unsigned size = __clusterSizeInBlocks(), peer = (__clusterRelativeBlockRank() + 1) % size, mask = 1u + (unsigned)(in[3] % 255);
  const void* own = words + here;
  const word_t* next = static_cast<const word_t*>(__cluster_map_shared_rank(words, peer));
  const void* shared = in[3] & 1 ? own : next + here;
  const void* place = in[3] % 3 ? shared : in;
#include "clusters.inc"
  BARRIER();  // no block ends while another one reads
}
