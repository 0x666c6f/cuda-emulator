// SPDX-License-Identifier: Apache-2.0
// In front of the header of this name in libcu++. There a thread that waits, in a barrier, a latch, a semaphore or an atomic, looks a few times and then lets others run with
// sched_yield. The lanes of the emulator are fibers of one host thread, and no other one runs meanwhile: what a lane waits for cannot come, so it stops with a message.
#ifndef CUDA_EMU_CCCL_THREADING_SUPPORT_H
#define CUDA_EMU_CCCL_THREADING_SUPPORT_H

#include "../../../../cuda_emu.h"
#include <chrono>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>

namespace emu {
inline int others_run() {
  if (B.cur && B.cur->state == RUN) stop("a lane waits in libcu++ for another lane, which cannot run meanwhile");
  return ::sched_yield();
}
}  // namespace emu

#define sched_yield ::emu::others_run
#include_next <cuda/std/__thread/threading_support.h>
#undef sched_yield

#endif
