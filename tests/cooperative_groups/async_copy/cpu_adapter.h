// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cooperative_groups.h>

// Fixture adapter for the aligned global-to-shared path only.
namespace cooperative_groups {
template<class G>
void memcpy_async(const G& group, unsigned char* dst, const unsigned char* src, size_t bytes) {
  constexpr size_t width = 16;
  if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | bytes) % width)
    emu::stop("async-copy fixture expects 16-byte alignment");
  for (size_t i = group.thread_rank() * width; i < bytes; i += group.size() * width)
    emu::copy_async(dst + i, src + i, width);
  emu::copies_commit();
#ifdef CG_COPY_EARLY_SUBMIT
  emu::copies_wait<0>();
#endif
}

template<unsigned Stage, class G>
void wait_prior(const G& group) {
#ifdef CG_COPY_EARLY_WAIT
  emu::copies_wait<0>();
#else
  emu::copies_wait<Stage>();
#endif
  group.sync();
}

template<class G>
void wait(const G& group) {
  wait_prior<0>(group);
}
}
