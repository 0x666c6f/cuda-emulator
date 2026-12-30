/* cuda_awbarrier_primitives.h — in place of the toolkit's, whose functions are PTX. Each does what its instruction does, and what PTX leaves undefined stops. */
#ifndef CUDA_EMU_CUDA_AWBARRIER_PRIMITIVES_H
#define CUDA_EMU_CUDA_AWBARRIER_PRIMITIVES_H

#include "../cuda_emu.h"

typedef uint64_t __mbarrier_t;
typedef uint64_t __mbarrier_token_t;

__host__ __device__ static inline uint32_t __mbarrier_maximum_count() { return (1u << 14) - 1u; }
__device__ static inline void __mbarrier_init(__mbarrier_t* barrier, uint32_t expected_count) { emu::mbarrier_init(barrier, expected_count); }
__device__ static inline void __mbarrier_inval(__mbarrier_t* barrier) { emu::mbarrier_inval(barrier); }
__device__ static inline __mbarrier_token_t __mbarrier_arrive(__mbarrier_t* barrier) { return emu::mbarrier_arrive(barrier, false); }
__device__ static inline __mbarrier_token_t __mbarrier_arrive_and_drop(__mbarrier_t* barrier) { return emu::mbarrier_arrive(barrier, true); }
__device__ static inline uint32_t __mbarrier_token_pending_count(__mbarrier_token_t token) { return emu::mbarrier_pending(token); }
__device__ static inline bool __mbarrier_test_wait(__mbarrier_t* barrier, __mbarrier_token_t token) { return emu::mbarrier_wait(barrier, token >> 63, false); }
__device__ static inline bool __mbarrier_test_wait_parity(__mbarrier_t* barrier, bool phase_parity) { return emu::mbarrier_wait(barrier, phase_parity, false); }
/* A device can come back before the time is over, and before the phase ends. Here the lane looks a second time when others had a turn. */
__device__ static inline bool __mbarrier_try_wait(__mbarrier_t* barrier, __mbarrier_token_t token, uint32_t) { return emu::mbarrier_wait(barrier, token >> 63, true); }
__device__ static inline bool __mbarrier_try_wait_parity(__mbarrier_t* barrier, bool phase_parity, uint32_t) { return emu::mbarrier_wait(barrier, phase_parity, true); }

#endif
