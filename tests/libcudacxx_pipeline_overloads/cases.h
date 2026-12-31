// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 <cuda/pipeline> and cuda::memcpy_async(..., cuda::pipeline<Scope>&) overload cases.
#pragma once

#include <cuda/barrier>
#include <cuda/pipeline>
#include <cuda/std/chrono>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#ifdef __CUDACC__
#define CUDA_EMU_PIPE_HD __host__ __device__
#else
#define CUDA_EMU_PIPE_HD
#endif

namespace pipeline_overload_checks {

struct SingleLaneGroup {
  CUDA_EMU_PIPE_HD void sync() const noexcept {}
  CUDA_EMU_PIPE_HD constexpr cuda::std::size_t size() const noexcept { return 1; }
  CUDA_EMU_PIPE_HD constexpr cuda::std::size_t thread_rank() const noexcept { return 0; }
};

using ThreadPipe = cuda::pipeline<cuda::thread_scope_thread>;
using BlockPipe = cuda::pipeline<cuda::thread_scope_block>;
using BlockState2 = cuda::pipeline_shared_state<cuda::thread_scope_block, 2>;
using BlockBarrier = cuda::barrier<cuda::thread_scope_block>;

// 1. Exact public type & signature checks:
static_assert(cuda::std::is_move_constructible_v<ThreadPipe>);
static_assert(!cuda::std::is_copy_constructible_v<ThreadPipe>);
static_assert(!cuda::std::is_copy_assignable_v<ThreadPipe>);
static_assert(cuda::std::is_move_constructible_v<BlockPipe>);
static_assert(!cuda::std::is_copy_constructible_v<BlockPipe>);
static_assert(!cuda::std::is_copy_assignable_v<BlockPipe>);
static_assert(!cuda::std::is_copy_constructible_v<BlockState2>);
static_assert(!cuda::std::is_move_constructible_v<BlockState2>);

static_assert(cuda::std::is_same_v<decltype(cuda::make_pipeline()), ThreadPipe>);
static_assert(cuda::std::is_same_v<
    decltype(cuda::make_pipeline(cuda::std::declval<const SingleLaneGroup&>(), cuda::std::declval<BlockState2*>())),
    BlockPipe>);
static_assert(cuda::std::is_same_v<
    decltype(cuda::make_pipeline(cuda::std::declval<const SingleLaneGroup&>(), cuda::std::declval<BlockState2*>(), cuda::std::size_t{1})),
    BlockPipe>);
static_assert(cuda::std::is_same_v<
    decltype(cuda::make_pipeline(cuda::std::declval<const SingleLaneGroup&>(), cuda::std::declval<BlockState2*>(), cuda::pipeline_role::producer)),
    BlockPipe>);

using AlignedGroupPipelineSig = cuda::async_contract_fulfillment (*)(
    const SingleLaneGroup&, uint32_t*, const uint32_t*, cuda::aligned_size_t<16>, BlockPipe&);
using SizedGroupPipelineSig = cuda::async_contract_fulfillment (*)(
    const SingleLaneGroup&, uint32_t*, const uint32_t*, cuda::std::size_t, BlockPipe&);
using VoidAlignedGroupPipelineSig = cuda::async_contract_fulfillment (*)(
    const SingleLaneGroup&, void*, const void*, cuda::aligned_size_t<16>, BlockPipe&);
using WaitPrior0Sig = void (*)(ThreadPipe&);
using ProducerCommitBarrierSig = void (*)(ThreadPipe&, BlockBarrier&);

static_assert(cuda::std::is_same_v<
    decltype(static_cast<AlignedGroupPipelineSig>(&cuda::memcpy_async<SingleLaneGroup, uint32_t, 16, cuda::thread_scope_block>)),
    AlignedGroupPipelineSig>);
static_assert(cuda::std::is_same_v<
    decltype(static_cast<SizedGroupPipelineSig>(&cuda::memcpy_async<SingleLaneGroup, uint32_t, cuda::thread_scope_block>)),
    SizedGroupPipelineSig>);
static_assert(cuda::std::is_same_v<
    decltype(static_cast<VoidAlignedGroupPipelineSig>(&cuda::memcpy_async<SingleLaneGroup, 16, cuda::thread_scope_block>)),
    VoidAlignedGroupPipelineSig>);
static_assert(cuda::std::is_same_v<
    decltype(static_cast<WaitPrior0Sig>(&cuda::pipeline_consumer_wait_prior<0>)),
    WaitPrior0Sig>);
static_assert(cuda::std::is_same_v<
    decltype(static_cast<ProducerCommitBarrierSig>(&cuda::pipeline_producer_commit<cuda::thread_scope_block>)),
    ProducerCommitBarrierSig>);

// 2. Deliberately wrong overload controls:
#ifdef CUDA_EMU_PIPE_FAULT_UNDER_ALIGNED
CUDA_EMU_PIPE_HD inline void bad_under_aligned(const SingleLaneGroup& g, uint32_t* d, const uint32_t* s, BlockPipe& p) {
  (void)cuda::memcpy_async(g, d, s, cuda::aligned_size_t<2>(16), p);
}
#endif

#ifdef CUDA_EMU_PIPE_FAULT_WAIT_PRIOR_BLOCK_SCOPE
CUDA_EMU_PIPE_HD inline void bad_wait_prior_scope(BlockPipe& p) {
  cuda::pipeline_consumer_wait_prior<0>(p);
}
#endif

#ifdef CUDA_EMU_PIPE_FAULT_COMMIT_BLOCK_PIPELINE
CUDA_EMU_PIPE_HD inline void bad_commit_block_pipe(BlockPipe& p, BlockBarrier& b) {
  cuda::pipeline_producer_commit(p, b);
}
#endif

CUDA_EMU_PIPE_HD inline uint64_t weighted_sum4(const uint32_t* a) noexcept {
  return static_cast<uint64_t>(a[0]) * 1ull + static_cast<uint64_t>(a[1]) * 2ull +
         static_cast<uint64_t>(a[2]) * 3ull + static_cast<uint64_t>(a[3]) * 4ull;
}

CUDA_EMU_PIPE_HD inline bool guards_intact(const uint32_t* pre, const uint32_t* post, uint32_t guard) noexcept {
  for (int i = 0; i < 4; ++i) {
    if (pre[i] != guard || post[i] != guard) return false;
  }
  return true;
}

CUDA_EMU_PIPE_HD inline uint64_t eval_case(int idx) noexcept {
  constexpr uint32_t kGuard = 0xA5A55A5Au;
  alignas(16) uint32_t src[4] = {11u, 22u, 33u, 44u};
  alignas(16) uint32_t src2[4] = {101u, 202u, 303u, 404u};
  alignas(16) uint32_t buf[12] = {
      kGuard, kGuard, kGuard, kGuard,
      0u, 0u, 0u, 0u,
      kGuard, kGuard, kGuard, kGuard};
  uint32_t* dst = buf + 4;
  SingleLaneGroup g{};

  switch (idx) {
    // Group 0: thread_pipeline_copies (0..7)
    case 0: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 1: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src2, cuda::std::size_t{16}, p);
      p.producer_commit();
      cuda::pipeline_consumer_wait_prior<0>(p);
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 2: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(static_cast<void*>(dst), static_cast<const void*>(src), cuda::aligned_size_t<8>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 3: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(static_cast<void*>(dst), static_cast<const void*>(src2), cuda::std::size_t{16}, p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 4: {
      dst[0] = 7u; dst[1] = 8u; dst[2] = 9u; dst[3] = 10u;
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::std::size_t{0}, p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 5: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      const bool waited = p.consumer_wait_for(cuda::std::chrono::nanoseconds(0));
      p.consumer_release();
      return weighted_sum4(dst) * 10ull + (waited ? 1ull : 0ull);
    }
    case 6: {
      auto p = cuda::make_pipeline();
      const bool q = p.quit();
      return q ? 111ull : 0ull;
    }
    case 7: {
      auto p = cuda::make_pipeline();
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const uint64_t r1 = weighted_sum4(dst);
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src2, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      return r1 * 10000ull + weighted_sum4(dst);
    }

    // Group 1: block_pipeline_group_aligned (8..15)
    case 8: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
#ifdef CUDA_EMU_PIPE_FAULT_WRONG_BYTE_COUNT
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<4>(12), p);
#else
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<16>(16), p);
#endif
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 9: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src2, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 10: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<8>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const uint64_t r1 = weighted_sum4(dst);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src2, cuda::aligned_size_t<8>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return r1 * 100000ull + weighted_sum4(dst) * 10ull + (q ? 1ull : 0ull);
    }
    case 11: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<4>(16), p);
      p.producer_commit();
      const bool ok = p.consumer_wait_for(cuda::std::chrono::nanoseconds(1000));
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (ok ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 12: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      uint64_t acc = 0;
      for (uint32_t round = 0; round < 3; ++round) {
        alignas(16) uint32_t rsrc[4] = {round + 1u, round + 2u, round + 3u, round + 4u};
        p.producer_acquire();
        (void)cuda::memcpy_async(g, dst, rsrc, cuda::aligned_size_t<16>(16), p);
        p.producer_commit();
        p.consumer_wait();
        acc = acc * 100ull + weighted_sum4(dst);
        p.consumer_release();
      }
      const bool q = p.quit();
      return acc * 10ull + (q && guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }
    case 13: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      dst[0] = 5u; dst[1] = 6u; dst[2] = 7u; dst[3] = 8u;
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<16>(0), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 14: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      auto p2 = cuda::std::move(p);
      p2.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<16>(16), p2);
      p2.producer_commit();
      p2.consumer_wait();
      p2.consumer_release();
      const bool q = p2.quit();
      return weighted_sum4(dst) * 10ull + (q ? 1ull : 0ull);
    }
    case 15: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      const bool active_before = p.__is_active();
      const bool released = p.quit();
      const bool active_after = p.__is_active();
      return (active_before ? 100ull : 0ull) + (released ? 10ull : 0ull) + (active_after ? 1ull : 0ull);
    }

    // Group 2: partitioned_pipeline_overloads (16..23)
    case 16: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(src), cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 17: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src2, cuda::std::size_t{16}, p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 18: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(src2), cuda::std::size_t{16}, p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 19: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 100ull + (guards_intact(buf, buf + 8, kGuard) ? 10ull : 0ull) + (q ? 1ull : 0ull);
    }
    case 20: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st, cuda::std::size_t{1});
      const bool active = p.__is_active();
      const bool released = p.quit();
      return (active ? 10ull : 0ull) + (released ? 1ull : 0ull);
    }
    case 21: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st, cuda::pipeline_role::producer);
      const bool active = p.__is_active();
      const bool released = p.quit();
      return (active ? 20ull : 0ull) + (released ? 1ull : 0ull);
    }
    case 22: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st, cuda::pipeline_role::consumer);
      const bool active = p.__is_active();
      const bool released = p.quit();
      return (active ? 30ull : 0ull) + (released ? 1ull : 0ull);
    }
    case 23: {
      auto pt = cuda::make_pipeline();
      BlockBarrier b(1);
      pt.producer_acquire();
      (void)cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(16), pt);
      cuda::pipeline_producer_commit(pt, b);
      b.arrive_and_wait();
      pt.consumer_release();
      return weighted_sum4(dst) * 10ull + (guards_intact(buf, buf + 8, kGuard) ? 1ull : 0ull);
    }

    // Group 3: signature_and_traits (24..31)
    case 24: return static_cast<uint64_t>(cuda::pipeline_role::producer) * 10ull +
                    static_cast<uint64_t>(cuda::pipeline_role::consumer);
    case 25: return (cuda::std::is_move_constructible_v<ThreadPipe> ? 1ull : 0ull) +
                    (!cuda::std::is_copy_constructible_v<ThreadPipe> ? 2ull : 0ull) +
                    (!cuda::std::is_copy_assignable_v<ThreadPipe> ? 4ull : 0ull);
    case 26: return (cuda::std::is_move_constructible_v<BlockPipe> ? 1ull : 0ull) +
                    (!cuda::std::is_copy_constructible_v<BlockPipe> ? 2ull : 0ull) +
                    (!cuda::std::is_copy_assignable_v<BlockPipe> ? 4ull : 0ull);
    case 27: return (!cuda::std::is_copy_constructible_v<BlockState2> ? 1ull : 0ull) +
                    (!cuda::std::is_move_constructible_v<BlockState2> ? 2ull : 0ull) +
                    (sizeof(BlockState2) > 0 ? 4ull : 0ull);
    case 28: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      auto r = cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      (void)p.quit();
      return (cuda::std::is_same_v<decltype(r), cuda::async_contract_fulfillment> ? 1000ull : 0ull) +
             weighted_sum4(dst);
    }
    case 29: {
      BlockState2 st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      auto r = cuda::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(src2), cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      (void)p.quit();
      return (cuda::std::is_same_v<decltype(r), cuda::async_contract_fulfillment> ? 10000ull : 0ull) +
             weighted_sum4(dst);
    }
    case 30: {
      cuda::pipeline_shared_state<cuda::thread_scope_device, 2> st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 10ull + (q ? 1ull : 0ull);
    }
    case 31: {
      cuda::pipeline_shared_state<cuda::thread_scope_system, 2> st;
      auto p = cuda::make_pipeline(g, &st);
      p.producer_acquire();
      (void)cuda::memcpy_async(g, dst, src2, cuda::aligned_size_t<16>(16), p);
      p.producer_commit();
      p.consumer_wait();
      p.consumer_release();
      const bool q = p.quit();
      return weighted_sum4(dst) * 10ull + (q ? 1ull : 0ull);
    }
  }
  return 0;
}

}  // namespace pipeline_overload_checks
