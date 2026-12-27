/* SPDX-License-Identifier: Apache-2.0
 *
 * For `check.py link`: what the adapter and linked.cpp need of Sparkplug's common.cuh. The launcher only has the shape of
 * Sparkplug's: a static template that fills in a configuration and calls cudaLaunchKernelEx. */
#pragma once
#include <cuda_runtime.h>

#include <utility>

struct SpkRt {
  cudaStream_t stream, side;
  int lane;
  unsigned long long* probe_out;
};

/* Named by the adapter's packing helpers, which this check does not call. */
uint16_t f32_to_f16(float);
uint16_t f32_to_bf16(float);

template <class... K, class... A>
static inline void spk_launch_alone(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  const cudaLaunchConfig_t config = {grid, block, smem, rt->lane ? rt->side : rt->stream, nullptr, 0};
  (void)cudaLaunchKernelEx(&config, kernel, std::forward<A>(args)...);
}

namespace emu {
inline SpkRt* runtime(int) { return new SpkRt(); }
}  // namespace emu
