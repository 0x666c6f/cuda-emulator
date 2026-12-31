// SPDX-License-Identifier: Apache-2.0
// Print the C++17 host ABI of the external semaphore signal parameters.
#include <cuda.h>

#include <cstddef>
#include <cstdio>

int main() {
  std::printf("host pointer_size=%zu size_t_size=%zu int_size=%zu uint_size=%zu ulonglong_size=%zu uchar_size=%zu\n",
              sizeof(void*), sizeof(size_t), sizeof(int), sizeof(unsigned int),
              sizeof(unsigned long long), sizeof(unsigned char));
  std::printf("CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS size=%zu align=%zu params=%zu flags=%zu reserved=%zu params_size=%zu fence=%zu fence_value=%zu nvSciSync=%zu nvSciSync_fence=%zu nvSciSync_reserved=%zu keyedMutex=%zu keyedMutex_key=%zu params_reserved=%zu fence_size=%zu fence_value_size=%zu nvSciSync_size=%zu nvSciSync_fence_size=%zu nvSciSync_reserved_size=%zu keyedMutex_size=%zu keyedMutex_key_size=%zu params_reserved_size=%zu params_reserved_element_size=%zu flags_size=%zu reserved_size=%zu reserved_element_size=%zu\n",
              sizeof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS),
              alignof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, flags),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, reserved),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.fence),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.fence.value),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.nvSciSync),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.nvSciSync.fence),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.nvSciSync.reserved),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.keyedMutex),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.keyedMutex.key),
              offsetof(CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS, params.reserved),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.fence),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.fence.value),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.nvSciSync),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.nvSciSync.fence),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.nvSciSync.reserved),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.keyedMutex),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.keyedMutex.key),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.reserved),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->params.reserved[0]),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->flags),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->reserved),
              sizeof(((CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS*)0)->reserved[0]));
  return std::ferror(stdout) ? 1 : 0;
}
