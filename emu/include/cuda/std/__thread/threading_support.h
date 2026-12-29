// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++. There a thread that waits on the host, in an atomic, a latch, a semaphore or a barrier, looks a few times, then calls sched_yield, and nanosleep
// once some 40 us have gone by. The lanes of a kernel are fibers of one host thread, so neither would let another lane run: here both do. Outside a kernel they are the system's.
#ifndef CUDA_EMU_CCCL_THREADING_SUPPORT_H
#define CUDA_EMU_CCCL_THREADING_SUPPORT_H

#if !__has_include_next(<cuda/std/__thread/threading_support.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#if defined(__CUDACC__) && !defined(CUDA_EMU_NVCC)  // nvcc itself
#include_next <cuda/std/__thread/threading_support.h>
#else

// What the header includes, before the two names mean something else
#include <chrono>
#include <stdint.h>
#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <time.h>
#include <unistd.h>

namespace emu {
// Of cuda_emu.h, which a source may want to include later, with switches in front
bool launching();
void look_again();
void sleep_lane(uint32_t nanoseconds);

inline int lane_yields() {
  if (!launching()) return ::sched_yield();
  look_again();
  return 0;
}
inline int lane_sleeps(const timespec* time, timespec* left) {
  if (!launching()) return ::nanosleep(time, left);
  sleep_lane(time->tv_sec ? 1000000000u : uint32_t(time->tv_nsec));
  return 0;
}
}  // namespace emu

#pragma push_macro("sched_yield")
#pragma push_macro("nanosleep")
#undef sched_yield
#undef nanosleep
#define sched_yield ::emu::lane_yields
#define nanosleep ::emu::lane_sleeps
#include_next <cuda/std/__thread/threading_support.h>
#pragma pop_macro("nanosleep")
#pragma pop_macro("sched_yield")

#endif
#endif
