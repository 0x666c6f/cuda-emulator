/* cuda_pipeline_primitives.h — in place of the toolkit's, whose functions are PTX. */
#ifndef CUDA_EMU_CUDA_PIPELINE_PRIMITIVES_H
#define CUDA_EMU_CUDA_PIPELINE_PRIMITIVES_H

#include "cuda_awbarrier_primitives.h"

__device__ static inline void __pipeline_memcpy_async(void* __restrict__ dst_shared, const void* __restrict__ src_global, size_t size_and_align, size_t zfill = 0) {
  if (size_and_align != 4 && size_and_align != 8 && size_and_align != 16) emu::stop("__pipeline_memcpy_async copies 4, 8 or 16 bytes");
  if (zfill > size_and_align) emu::stop("__pipeline_memcpy_async fills more bytes than it copies");
  emu::copy_async_filled(dst_shared, src_global, uint32_t(size_and_align), uint32_t(size_and_align - zfill));
}
__device__ static inline void __pipeline_commit() { emu::copies_commit(); }
__device__ static inline void __pipeline_wait_prior(size_t prior) {
  switch (prior) {
    case 0: return emu::copies_wait<0>();
    case 1: return emu::copies_wait<1>();
    case 2: return emu::copies_wait<2>();
    case 3: return emu::copies_wait<3>();
    case 4: return emu::copies_wait<4>();
    case 5: return emu::copies_wait<5>();
    case 6: return emu::copies_wait<6>();
    case 7: return emu::copies_wait<7>();
    default: return emu::copies_wait<8>();
  }
}
__device__ static inline void __pipeline_arrive_on(__mbarrier_t* barrier) { emu::copies_arrive_on(barrier); }

#endif
