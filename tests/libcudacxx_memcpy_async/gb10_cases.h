// SPDX-License-Identifier: Apache-2.0
// Bounded GB10 parity cases for cuda::memcpy_async with cuda::barrier
// (both implicit __empty_completion and explicit completion stages).
// Shared unchanged between device.cu (nvcc sm_121a) and the emulator host test.
#ifndef CUDA_EMU_TESTS_LIBCUDACXX_MEMCPY_ASYNC_GB10_CASES_H
#define CUDA_EMU_TESTS_LIBCUDACXX_MEMCPY_ASYNC_GB10_CASES_H

#include <cuda/barrier>
#include <cuda/std/chrono>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <string.h>

namespace memcpy_async_gb10 {

#ifdef __CUDACC__
#define MA_HD __host__ __device__
#define MA_DEV __device__
#else
#define MA_HD
#define MA_DEV
#endif

static constexpr uint32_t kGuardBytes = 32;
static constexpr uint32_t kPayloadBytes = 64;
static constexpr uint32_t kBufBytes = kGuardBytes + kPayloadBytes + kGuardBytes;  // 128 bytes = 16 uint64_t words
static constexpr uint32_t kBufWords = kBufBytes / 8;  // 16
static constexpr uint8_t kLeadGuard = 0x5Cu;
static constexpr uint8_t kTrailGuard = 0xC5u;

struct CaseSpec {
  const char* name;
  uint32_t count;
};

static constexpr CaseSpec kCases[] = {
    {"implicit_single_overloads", 4 * kBufWords},       // 64
    {"implicit_group_overloads", 4 * kBufWords},        // 64
    {"implicit_scopes_and_zero", 4 * kBufWords},        // 64
    {"explicit_single_overloads", 4 * (kBufWords + 2)}, // 72
    {"explicit_group_overloads", 4 * (kBufWords + 2)},  // 72
    {"explicit_scopes_and_drop", 4 * (kBufWords + 2)},  // 72
};
static constexpr uint32_t kNumCases = sizeof(kCases) / sizeof(kCases[0]);
static constexpr uint32_t kTotalWords = 64 + 64 + 64 + 72 + 72 + 72;  // 408

struct BlockGroup32 {
  MA_DEV void sync() const { __syncthreads(); }
  MA_DEV cuda::std::size_t size() const { return 32; }
  MA_DEV cuda::std::size_t thread_rank() const { return static_cast<cuda::std::size_t>(threadIdx.x); }
};

struct ExplicitStageComp {
  uint32_t* hits;
  uint32_t* sig;
  uint32_t tag;
  MA_HD void operator()() const noexcept {
    uint32_t h = ++(*hits);
    *sig = (tag << 16) ^ (h * 0x9E37u);
  }
};

struct alignas(16) GuardedBuf {
  uint8_t lead[kGuardBytes];
  uint8_t body[kPayloadBytes];
  uint8_t trail[kGuardBytes];
};

MA_HD inline void fill_src(uint8_t* src, uint32_t round_id) {
  for (uint32_t i = 0; i < kPayloadBytes; ++i) {
    src[i] = static_cast<uint8_t>((round_id * 37u + i * 13u + 7u) & 0xFFu);
  }
}

MA_HD inline void reset_guarded(GuardedBuf& buf, uint8_t fill_byte) {
  for (uint32_t i = 0; i < kGuardBytes; ++i) buf.lead[i] = kLeadGuard;
  for (uint32_t i = 0; i < kPayloadBytes; ++i) buf.body[i] = fill_byte;
  for (uint32_t i = 0; i < kGuardBytes; ++i) buf.trail[i] = kTrailGuard;
}

MA_HD inline void emit_buf(uint64_t* out, const GuardedBuf& buf) {
  const uint8_t* raw = buf.lead;
  for (uint32_t w = 0; w < kBufWords; ++w) {
    uint64_t v = 0;
    for (uint32_t b = 0; b < 8; ++b) {
      v |= static_cast<uint64_t>(raw[w * 8 + b]) << (b * 8);
    }
    out[w] = v;
  }
}

// Run all 6 cases in a single 32-thread block.
// g_src: 64-byte aligned global source buffer (>= 64 bytes)
// g_dst: global GuardedBuf for device/system scope tests
// out:   kTotalWords uint64_t output buffer
MA_DEV inline void run_all_block32(uint8_t* g_src, GuardedBuf* g_dst, uint64_t* out) {
  __shared__ GuardedBuf s_dst;
#ifdef __CUDACC__
#pragma nv_diag_suppress static_var_with_dynamic_init
#endif
  __shared__ cuda::barrier<cuda::thread_scope_block> s_bar_imp;
  __shared__ cuda::barrier<cuda::thread_scope_block, ExplicitStageComp> s_bar_exp;
  __shared__ cuda::barrier<cuda::thread_scope_thread> s_bar_thr;
  __shared__ cuda::barrier<cuda::thread_scope_thread, ExplicitStageComp> s_bar_thr_exp;
  __shared__ cuda::barrier<cuda::thread_scope_device> s_bar_dev;
  __shared__ cuda::barrier<cuda::thread_scope_device, ExplicitStageComp> s_bar_dev_exp;
  __shared__ cuda::barrier<cuda::thread_scope_system> s_bar_sys;
  __shared__ cuda::barrier<cuda::thread_scope_system, ExplicitStageComp> s_bar_sys_exp;
#ifdef __CUDACC__
#pragma nv_diag_default static_var_with_dynamic_init
#endif
  __shared__ uint32_t s_hits;
  __shared__ uint32_t s_sig;

  uint32_t off = 0;
  const bool lead = (threadIdx.x == 0);

  // Case 1: implicit_single_overloads (4 rounds x 16 words = 64)
  if (lead) {
    init(&s_bar_imp, 1);
    for (uint32_t r = 0; r < 4; ++r) {
      fill_src(g_src, 10u + r);
      reset_guarded(s_dst, static_cast<uint8_t>(0x10u + r));
      if (r == 0) {
        (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_imp);
        auto tok = s_bar_imp.arrive();
        s_bar_imp.wait(cuda::std::move(tok));
      } else if (r == 1) {
        (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_imp);
        s_bar_imp.arrive_and_wait();
      } else if (r == 2) {
        (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_imp);
        (void)s_bar_imp.arrive();
        s_bar_imp.wait_parity(false);
      } else {
        (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_imp);
        auto tok = s_bar_imp.arrive();
        while (!s_bar_imp.try_wait_for(cuda::std::move(tok), cuda::std::chrono::nanoseconds(1000))) {}
      }
      emit_buf(out + off + r * kBufWords, s_dst);
    }
  }
  __syncthreads();
  off += 4 * kBufWords;

  // Case 2: implicit_group_overloads (4 rounds x 16 words = 64)
  if (lead) init(&s_bar_imp, 32);
  __syncthreads();
  {
    BlockGroup32 grp{};
    for (uint32_t r = 0; r < 4; ++r) {
      if (lead) {
        fill_src(g_src, 20u + r);
        reset_guarded(s_dst, static_cast<uint8_t>(0x20u + r));
      }
      __syncthreads();
      if (r == 0) {
        (void)cuda::memcpy_async(grp, reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_imp);
      } else if (r == 1) {
        (void)cuda::memcpy_async(grp, reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_imp);
      } else if (r == 2) {
        (void)cuda::memcpy_async(grp, static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_imp);
      } else {
        (void)cuda::memcpy_async(grp, static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_imp);
      }
      auto tok = s_bar_imp.arrive();
      __syncthreads();
      s_bar_imp.wait(cuda::std::move(tok));
      __syncthreads();
      if (lead) emit_buf(out + off + r * kBufWords, s_dst);
      __syncthreads();
    }
  }
  off += 4 * kBufWords;

  // Case 3: implicit_scopes_and_zero (4 rounds x 16 words = 64)
  if (lead) {
    // r == 0: thread_scope_thread -> shared dst
    init(&s_bar_thr, 1);
    fill_src(g_src, 30u);
    reset_guarded(s_dst, 0x30u);
    (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                             reinterpret_cast<const uint32_t*>(g_src),
                             static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_thr);
    s_bar_thr.arrive_and_wait();
    emit_buf(out + off + 0 * kBufWords, s_dst);

    // r == 1: thread_scope_device -> global dst
    init(&s_bar_dev, 1);
    fill_src(g_src, 31u);
    reset_guarded(*g_dst, 0x31u);
    (void)cuda::memcpy_async(static_cast<void*>(g_dst->body),
                             static_cast<const void*>(g_src),
                             cuda::aligned_size_t<16>(kPayloadBytes), s_bar_dev);
    auto tok_d = s_bar_dev.arrive();
    s_bar_dev.wait(cuda::std::move(tok_d));
    emit_buf(out + off + 1 * kBufWords, *g_dst);

    // r == 2: thread_scope_system -> global dst
    init(&s_bar_sys, 1);
    fill_src(g_src, 32u);
    reset_guarded(*g_dst, 0x32u);
    (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(g_dst->body),
                             reinterpret_cast<const uint32_t*>(g_src),
                             cuda::aligned_size_t<16>(kPayloadBytes), s_bar_sys);
    (void)s_bar_sys.arrive();
    s_bar_sys.wait_parity(false);
    emit_buf(out + off + 2 * kBufWords, *g_dst);

    // r == 3: 0-byte copy preserves initial body + guards untouched
    init(&s_bar_imp, 1);
    fill_src(g_src, 33u);
    reset_guarded(s_dst, 0x33u);
    (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                             static_cast<const void*>(g_src),
                             static_cast<cuda::std::size_t>(0), s_bar_imp);
    s_bar_imp.arrive_and_wait();
#ifdef CUDA_EMU_FAULT_WRONG_GUARD
    s_dst.trail[kGuardBytes - 1] ^= 0x01u;
#endif
    emit_buf(out + off + 3 * kBufWords, s_dst);
  }
  __syncthreads();
  off += 4 * kBufWords;

  // Case 4: explicit_single_overloads (4 rounds x 18 words = 72)
  if (lead) {
    s_hits = 0;
    s_sig = 0;
    init(&s_bar_exp, 1, ExplicitStageComp{&s_hits, &s_sig, 0x101u});
    for (uint32_t r = 0; r < 4; ++r) {
      fill_src(g_src, 40u + r);
      reset_guarded(s_dst, static_cast<uint8_t>(0x40u + r));
      if (r == 0) {
        (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_exp);
        auto tok = s_bar_exp.arrive();
        s_bar_exp.wait(cuda::std::move(tok));
      } else if (r == 1) {
        (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_exp);
        s_bar_exp.arrive_and_wait();
      } else if (r == 2) {
        (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_exp);
        auto tok = s_bar_exp.arrive();
        s_bar_exp.wait(cuda::std::move(tok));
      } else {
        (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_exp);
        s_bar_exp.arrive_and_wait();
      }
      uint64_t* slot = out + off + r * (kBufWords + 2);
      emit_buf(slot, s_dst);
      slot[kBufWords] = s_hits;
      slot[kBufWords + 1] = s_sig;
    }
  }
  __syncthreads();
  off += 4 * (kBufWords + 2);

  // Case 5: explicit_group_overloads (4 rounds x 18 words = 72)
  if (lead) {
    s_hits = 0;
    s_sig = 0;
    init(&s_bar_exp, 32, ExplicitStageComp{&s_hits, &s_sig, 0x202u});
  }
  __syncthreads();
  {
    BlockGroup32 grp{};
    for (uint32_t r = 0; r < 4; ++r) {
      if (lead) {
        fill_src(g_src, 50u + r);
        reset_guarded(s_dst, static_cast<uint8_t>(0x50u + r));
      }
      __syncthreads();
      if (r == 0) {
        (void)cuda::memcpy_async(grp, reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_exp);
      } else if (r == 1) {
        (void)cuda::memcpy_async(grp, reinterpret_cast<uint32_t*>(s_dst.body),
                                 reinterpret_cast<const uint32_t*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_exp);
      } else if (r == 2) {
        (void)cuda::memcpy_async(grp, static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_exp);
      } else {
        (void)cuda::memcpy_async(grp, static_cast<void*>(s_dst.body),
                                 static_cast<const void*>(g_src),
                                 cuda::aligned_size_t<16>(kPayloadBytes), s_bar_exp);
      }
      auto tok = s_bar_exp.arrive();
      __syncthreads();
      s_bar_exp.wait(cuda::std::move(tok));
      __syncthreads();
      if (lead) {
        uint64_t* slot = out + off + r * (kBufWords + 2);
        emit_buf(slot, s_dst);
        slot[kBufWords] = s_hits;
        slot[kBufWords + 1] = s_sig;
      }
      __syncthreads();
    }
  }
  off += 4 * (kBufWords + 2);

  // Case 6: explicit_scopes_and_drop (4 rounds x 18 words = 72)
  if (lead) {
    s_hits = 0;
    s_sig = 0;

    // r == 0: thread_scope_thread with ExplicitStageComp
    init(&s_bar_thr_exp, 1, ExplicitStageComp{&s_hits, &s_sig, 0x301u});
    fill_src(g_src, 60u);
    reset_guarded(s_dst, 0x60u);
    (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(s_dst.body),
                             reinterpret_cast<const uint32_t*>(g_src),
                             static_cast<cuda::std::size_t>(kPayloadBytes), s_bar_thr_exp);
    s_bar_thr_exp.arrive_and_wait();
    {
      uint64_t* slot = out + off + 0 * (kBufWords + 2);
      emit_buf(slot, s_dst);
      slot[kBufWords] = s_hits;
      slot[kBufWords + 1] = s_sig;
    }

    // r == 1: thread_scope_device with ExplicitStageComp
    init(&s_bar_dev_exp, 1, ExplicitStageComp{&s_hits, &s_sig, 0x302u});
    fill_src(g_src, 61u);
    reset_guarded(*g_dst, 0x61u);
    (void)cuda::memcpy_async(static_cast<void*>(g_dst->body),
                             static_cast<const void*>(g_src),
                             cuda::aligned_size_t<16>(kPayloadBytes), s_bar_dev_exp);
    auto tok_de = s_bar_dev_exp.arrive();
    s_bar_dev_exp.wait(cuda::std::move(tok_de));
    {
      uint64_t* slot = out + off + 1 * (kBufWords + 2);
      emit_buf(slot, *g_dst);
      slot[kBufWords] = s_hits;
      slot[kBufWords + 1] = s_sig;
    }

    // r == 2: thread_scope_system with ExplicitStageComp
    init(&s_bar_sys_exp, 1, ExplicitStageComp{&s_hits, &s_sig, 0x303u});
    fill_src(g_src, 62u);
    reset_guarded(*g_dst, 0x62u);
    (void)cuda::memcpy_async(reinterpret_cast<uint32_t*>(g_dst->body),
                             reinterpret_cast<const uint32_t*>(g_src),
                             cuda::aligned_size_t<16>(kPayloadBytes), s_bar_sys_exp);
    s_bar_sys_exp.arrive_and_wait();
    {
      uint64_t* slot = out + off + 2 * (kBufWords + 2);
      emit_buf(slot, *g_dst);
      slot[kBufWords] = s_hits;
      slot[kBufWords + 1] = s_sig;
    }

    // r == 3: arrive_and_drop + 0-byte copy on explicit block barrier
    init(&s_bar_exp, 1, ExplicitStageComp{&s_hits, &s_sig, 0x304u});
    fill_src(g_src, 63u);
    reset_guarded(s_dst, 0x63u);
    (void)cuda::memcpy_async(static_cast<void*>(s_dst.body),
                             static_cast<const void*>(g_src),
                             static_cast<cuda::std::size_t>(0), s_bar_exp);
    s_bar_exp.arrive_and_drop();
    {
      uint64_t* slot = out + off + 3 * (kBufWords + 2);
      emit_buf(slot, s_dst);
      slot[kBufWords] = s_hits;
      slot[kBufWords + 1] = s_sig;
    }
  }
  __syncthreads();
}

}  // namespace memcpy_async_gb10

#endif
