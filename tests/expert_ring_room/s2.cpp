// SPDX-License-Identifier: Apache-2.0
// The unchanged k08_s2.cu, whole, for its spk_s2_takes and spk_s2_experts. No kernel of it may launch here.
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#define SPARKPLUG_EMU_ATOMIC_OR_U32
#define SPARKPLUG_EMU_ATOMIC_MAX_U32
#define SPARKPLUG_EMU_SHFL_SYNC
#include <cuda_emu.h>  // the adapter's

namespace {
thread_local uint32_t smem[1];  // the kernels' `extern __shared__` array, for the linker
int cudaMemsetAsync(void*, int, size_t, cudaStream_t) { emu::stop("a memset of k08_s2.cu"); }
#undef spk_launch
template <class... K, class... A>
void no_launch(SpkRt*, void (*)(K...), dim3, dim3, size_t, A&&...) {
  emu::stop("a kernel of k08_s2.cu");
}
}  // namespace
#define spk_launch no_launch
#define spk_launch_alone no_launch
#include "k08_s2.cu"
