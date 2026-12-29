/* cuda_awbarrier.h — in place of the toolkit's, whose functions are PTX: the same names, types and answers. */
#ifndef CUDA_EMU_CUDA_AWBARRIER_H
#define CUDA_EMU_CUDA_AWBARRIER_H

#include "cuda_awbarrier_primitives.h"

namespace nvcuda {
namespace experimental {

/* On the architecture of a GB10. On an older one than sm_90 the toolkit's class counts differently. */
class awbarrier {
 public:
  class arrival_token {
   public:
    arrival_token() = default;
    __device__ uint32_t pending_count() const { return __mbarrier_token_pending_count(token); }

   private:
    explicit arrival_token(__mbarrier_token_t t) : token(t) {}
    __mbarrier_token_t token;
    friend class awbarrier;
  };
  awbarrier() = default;
  awbarrier(const awbarrier&) = delete;
  awbarrier& operator=(const awbarrier&) = delete;

  __device__ arrival_token arrive() { return arrival_token(__mbarrier_arrive(&barrier)); }
  __device__ arrival_token arrive_and_drop() { return arrival_token(__mbarrier_arrive_and_drop(&barrier)); }
  __device__ bool timed_wait(arrival_token token, uint32_t hint_cycles) {
    return until(hint_cycles, [&] { return __mbarrier_test_wait(&barrier, token.token); });
  }
  __device__ bool timed_wait_parity(bool phase, uint32_t hint_cycles) {
    return until(hint_cycles, [&] { return __mbarrier_test_wait_parity(&barrier, phase); });
  }
  __device__ void wait(arrival_token token) {
    while (!timed_wait(token, ~0u)) {}
  }
  __device__ void arrive_and_wait() { wait(arrive()); }
  __device__ bool try_wait(arrival_token token, uint32_t max_sleep) { return __mbarrier_try_wait(&barrier, token.token, max_sleep); }
  __device__ bool try_wait_parity(bool phase, uint32_t max_sleep) { return __mbarrier_try_wait_parity(&barrier, phase, max_sleep); }
  __host__ __device__ static constexpr uint32_t max() { return (1u << 14) - 1u; }

 private:
  template <class Ended>
  static bool until(uint32_t cycles, const Ended& ended) {
    if (ended()) return true;
    for (const uint64_t start = emu::clock_cycles(); emu::clock_cycles() - start < cycles;)
      if (ended()) return true;
    return false;
  }
  __mbarrier_t barrier;
  friend __device__ inline void init(awbarrier* barrier, uint32_t expected_count);
  friend __device__ inline void inval(awbarrier* barrier);
  friend class pipeline;
};
static_assert(sizeof(awbarrier) == 8 && alignof(awbarrier) == 8, "a barrier is one word");

__device__ inline void init(awbarrier* barrier, uint32_t expected_count) { __mbarrier_init(&barrier->barrier, expected_count); }
__device__ inline void inval(awbarrier* barrier) { __mbarrier_inval(&barrier->barrier); }

}  // namespace experimental
}  // namespace nvcuda

#endif
