// SPDX-License-Identifier: Apache-2.0
// Standalone CPU fixture for libcu++ cuda::memcpy_async with cuda::barrier.
// Checks completion after arrive and wait, untouched guard bytes, multiple rounds,
// an early-completion control (poison before wait), and scheduler-limited combinations.
#include "api.h"
#include "cuda_builtins.h"
#include <cuda/barrier>
#include <cuda/std/utility>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

namespace {

constexpr size_t kGuard = 64;
constexpr uint8_t kPoison = 0xA5;

struct BlockGroup {
  uint32_t rank;
  uint32_t count;
  void sync() const { __syncthreads(); }
  size_t size() const { return count; }
  size_t thread_rank() const { return rank; }
};

uint8_t guard_byte(size_t i) {
  uint8_t b = static_cast<uint8_t>(0x3Cu ^ ((i * 13u + 7u) & 0xFFu));
  return b == kPoison ? 0x3Du : b;
}

uint8_t payload_byte(uint32_t round, size_t i) {
  uint8_t b = static_cast<uint8_t>((round * 53u + i * 29u + 11u) & 0xFFu);
  return b == kPoison ? 0x5Au : b;
}

void fill_guarded(uint8_t* buf, size_t payload_bytes, uint8_t init_payload) {
  for (size_t i = 0; i < kGuard; ++i) buf[i] = guard_byte(i);
  memset(buf + kGuard, init_payload, payload_bytes);
  for (size_t i = 0; i < kGuard; ++i) buf[kGuard + payload_bytes + i] = guard_byte(i + 1000u);
}

void fill_source(uint8_t* src, size_t payload_bytes, uint32_t round) {
  for (size_t i = 0; i < payload_bytes; ++i) src[i] = payload_byte(round, i);
}

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "libcudacxx_memcpy_async: %s\n", what);
  fflush(stderr);
  _exit(1);
}

void check_guards(const uint8_t* buf, size_t payload_bytes, const char* tag) {
  for (size_t i = 0; i < kGuard; ++i) {
    if (buf[i] != guard_byte(i)) {
      fprintf(stderr, "libcudacxx_memcpy_async: leading guard corrupted in %s at %zu (got 0x%02x, want 0x%02x)\n",
              tag, i, buf[i], guard_byte(i));
      fflush(stderr);
      _exit(1);
    }
    if (buf[kGuard + payload_bytes + i] != guard_byte(i + 1000u)) {
      fprintf(stderr, "libcudacxx_memcpy_async: trailing guard corrupted in %s at %zu (got 0x%02x, want 0x%02x)\n",
              tag, i, buf[kGuard + payload_bytes + i], guard_byte(i + 1000u));
      fflush(stderr);
      _exit(1);
    }
  }
}

void check_poisoned(const uint8_t* dst, const uint8_t* src, size_t payload_bytes, const char* tag) {
  if (payload_bytes == 0) return;
  if (memcmp(dst, src, payload_bytes) == 0) {
    fprintf(stderr, "libcudacxx_memcpy_async: early completion detected in %s\n", tag);
    fflush(stderr);
    _exit(1);
  }
  for (size_t i = 0; i < payload_bytes; ++i) {
    if (dst[i] != kPoison) {
      fprintf(stderr, "libcudacxx_memcpy_async: expected poison 0xA5 in %s at %zu, got 0x%02x\n", tag, i, dst[i]);
      fflush(stderr);
      _exit(1);
    }
  }
}

void check_equal(const uint8_t* dst, const uint8_t* src, size_t payload_bytes, const char* tag) {
  if (payload_bytes == 0) return;
  if (memcmp(dst, src, payload_bytes) != 0) {
    fprintf(stderr, "libcudacxx_memcpy_async: payload mismatch in %s\n", tag);
    fflush(stderr);
    _exit(1);
  }
}

alignas(64) static uint8_t shared_mem[16384];
alignas(64) static uint8_t global_src[4096];
alignas(64) static uint8_t global_dst[4096];

template <cuda::thread_scope Scope>
void test_arrive_then_wait(const char* tag, bool in_shared) {
  constexpr size_t kBytes = 128;
  uint8_t* buf = in_shared ? shared_mem : global_dst;
  uint8_t* dst = buf + kGuard;
  fill_source(global_src, kBytes, 1u);

  cuda::barrier<Scope> bar(1);
  emu::run_grid(1, 32, 8192, [&] {
    if (threadIdx.x == 0) {
      fill_guarded(buf, kBytes, 0x11u);
      auto f = cuda::memcpy_async(dst, global_src, kBytes, bar);
      if (f != cuda::async_contract_fulfillment::async) fail("expected async fulfillment");
      check_poisoned(dst, global_src, kBytes, tag);
      check_guards(buf, kBytes, tag);

      auto tok = bar.arrive();
      check_poisoned(dst, global_src, kBytes, tag);
      check_guards(buf, kBytes, tag);

      bar.wait(cuda::std::move(tok));
      check_equal(dst, global_src, kBytes, tag);
      check_guards(buf, kBytes, tag);
    }
  });
}

void test_overloads_and_guard_bytes() {
  uint8_t* buf = shared_mem;
  uint8_t* dst = buf + kGuard;  // kGuard == 64, so 64-byte aligned

  auto run_one = [&](size_t bytes, uint32_t round, const char* tag, auto issue) {
    fill_source(global_src, bytes, round);
    cuda::barrier<cuda::thread_scope_block> bar(1);
    emu::run_grid(1, 32, 8192, [&] {
      if (threadIdx.x == 0) {
        fill_guarded(buf, bytes, 0x22u);
        issue(bar);
        check_poisoned(dst, global_src, bytes, tag);
        check_guards(buf, bytes, tag);
        bar.arrive_and_wait();
        check_equal(dst, global_src, bytes, tag);
        check_guards(buf, bytes, tag);
      }
    });
  };

  run_one(17, 10, "typed_u8", [&](auto& b) { cuda::memcpy_async(dst, global_src, 17, b); });
  run_one(34, 11, "typed_u16", [&](auto& b) {
    cuda::memcpy_async(reinterpret_cast<uint16_t*>(dst), reinterpret_cast<const uint16_t*>(global_src), 34, b);
  });
  run_one(64, 12, "typed_u32", [&](auto& b) {
    cuda::memcpy_async(reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(global_src), 64, b);
  });
  run_one(96, 13, "typed_u64", [&](auto& b) {
    cuda::memcpy_async(reinterpret_cast<uint64_t*>(dst), reinterpret_cast<const uint64_t*>(global_src), 96, b);
  });
  run_one(128, 14, "typed_aligned16", [&](auto& b) {
    cuda::memcpy_async(reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(global_src),
                       cuda::aligned_size_t<16>(128), b);
  });
  run_one(48, 15, "void_size", [&](auto& b) {
    cuda::memcpy_async(static_cast<void*>(dst), static_cast<const void*>(global_src), size_t{48}, b);
  });
  run_one(112, 16, "void_aligned16", [&](auto& b) {
    cuda::memcpy_async(static_cast<void*>(dst), static_cast<const void*>(global_src),
                       cuda::aligned_size_t<16>(112), b);
  });
  run_one(64, 17, "group_typed_size", [&](auto& b) {
    BlockGroup g{0, 1};
    cuda::memcpy_async(g, reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(global_src), size_t{64}, b);
  });
  run_one(128, 18, "group_typed_aligned16", [&](auto& b) {
    BlockGroup g{0, 1};
    cuda::memcpy_async(g, reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(global_src),
                       cuda::aligned_size_t<16>(128), b);
  });
  run_one(64, 19, "group_void_size", [&](auto& b) {
    BlockGroup g{0, 1};
    cuda::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(global_src), size_t{64}, b);
  });
  run_one(128, 20, "group_void_aligned16", [&](auto& b) {
    BlockGroup g{0, 1};
    cuda::memcpy_async(g, static_cast<void*>(dst), static_cast<const void*>(global_src),
                       cuda::aligned_size_t<16>(128), b);
  });
  run_one(0, 21, "zero_bytes", [&](auto& b) { cuda::memcpy_async(dst, global_src, size_t{0}, b); });
}

void test_multiple_rounds() {
  constexpr size_t kBytes = 96;
  uint8_t* buf0 = shared_mem;
  uint8_t* dst0 = buf0 + kGuard;
  uint8_t* buf1 = shared_mem + 512;
  uint8_t* dst1 = buf1 + kGuard;

  cuda::barrier<cuda::thread_scope_block> bar(1);
  emu::run_grid(1, 32, 8192, [&] {
    if (threadIdx.x != 0) return;

    // Round 0: arrive + try_wait_parity_for(0ns) (false before arrive, true after arrive)
    fill_guarded(buf0, kBytes, 0x01u);
    fill_source(global_src, kBytes, 100u);
    cuda::memcpy_async(dst0, global_src, kBytes, bar);
    if (bar.try_wait_parity_for(false, cuda::std::chrono::nanoseconds(0))) {
      fail("round 0 try_wait_parity_for succeeded before arrive");
    }
    check_poisoned(dst0, global_src, kBytes, "round0_pre_arrive");
    auto tok0 = bar.arrive();
    check_poisoned(dst0, global_src, kBytes, "round0_post_arrive");
    if (!bar.try_wait_for(cuda::std::move(tok0), cuda::std::chrono::nanoseconds(0))) {
      fail("round 0 try_wait_for failed after arrive");
    }
    check_equal(dst0, global_src, kBytes, "round0");
    check_guards(buf0, kBytes, "round0");

    // Round 1: arrive_and_wait on same barrier (phase parity = true)
    fill_source(global_src, kBytes, 101u);
    cuda::memcpy_async(dst0, global_src, kBytes, bar);
    check_poisoned(dst0, global_src, kBytes, "round1_pre_wait");
    bar.arrive_and_wait();
    check_equal(dst0, global_src, kBytes, "round1");
    check_guards(buf0, kBytes, "round1");

    // Round 2: arrive + wait_parity(false) (phase parity = false)
    fill_source(global_src, kBytes, 102u);
    cuda::memcpy_async(dst0, global_src, kBytes, bar);
    auto tok2 = bar.arrive();
    (void)tok2;
    check_poisoned(dst0, global_src, kBytes, "round2_post_arrive");
    bar.wait_parity(false);
    check_equal(dst0, global_src, kBytes, "round2");
    check_guards(buf0, kBytes, "round2");

    // Round 3: two disjoint copies attached to the same barrier phase
    fill_guarded(buf1, kBytes, 0x02u);
    fill_source(global_src, kBytes, 103u);
    fill_source(global_src + 256, kBytes, 104u);
    cuda::memcpy_async(dst0, global_src, kBytes, bar);
    cuda::memcpy_async(dst1, global_src + 256, kBytes, bar);
    check_poisoned(dst0, global_src, kBytes, "round3_slice0_pre");
    check_poisoned(dst1, global_src + 256, kBytes, "round3_slice1_pre");
    bar.arrive_and_wait();
    check_equal(dst0, global_src, kBytes, "round3_slice0");
    check_equal(dst1, global_src + 256, kBytes, "round3_slice1");
    check_guards(buf0, kBytes, "round3_slice0");
    check_guards(buf1, kBytes, "round3_slice1");
  });
}

void test_multi_lane_with_syncthreads() {
  constexpr size_t kBytes = 128;
  uint8_t* buf = shared_mem;
  uint8_t* dst = buf + kGuard;

  cuda::barrier<cuda::thread_scope_block> bar(32);
  emu::run_grid(1, 32, 8192, [&] {
    if (threadIdx.x == 0) fill_guarded(buf, kBytes, 0x33u);
    __syncthreads();
    BlockGroup g{threadIdx.x, blockDim.x};
    for (uint32_t round = 0; round < 4; ++round) {
      if (threadIdx.x == 0) fill_source(global_src, kBytes, 200u + round);
      __syncthreads();

      cuda::memcpy_async(g, dst, global_src, cuda::aligned_size_t<16>(kBytes), bar);
      auto tok = bar.arrive();
      __syncthreads();

      // All 32 lanes have arrived (phase flipped), but no lane has waited yet.
      if (threadIdx.x == 0) {
        check_poisoned(dst, global_src, kBytes, "multi_lane_post_arrive");
        check_guards(buf, kBytes, "multi_lane_post_arrive");
      }
      __syncthreads();

      bar.wait(cuda::std::move(tok));
      check_equal(dst, global_src, kBytes, "multi_lane_post_wait");
      check_guards(buf, kBytes, "multi_lane_post_wait");
      __syncthreads();
    }
  });
}

void test_per_lane_private_barriers() {
  constexpr size_t kBytes = 32;
  constexpr size_t kStride = 2 * kGuard + kBytes;

  emu::run_grid(1, 32, 8192, [&] {
    uint8_t* buf = shared_mem + threadIdx.x * kStride;
    uint8_t* dst = buf + kGuard;
    uint8_t* src = global_src + threadIdx.x * kBytes;
    fill_guarded(buf, kBytes, 0x44u);
    cuda::barrier<cuda::thread_scope_thread> bar(1);

    for (uint32_t round = 0; round < 3; ++round) {
      fill_source(src, kBytes, 300u + threadIdx.x * 10u + round);
      cuda::memcpy_async(dst, src, kBytes, bar);
      auto tok = bar.arrive();
      check_poisoned(dst, src, kBytes, "per_lane_pre_wait");
      bar.wait(cuda::std::move(tok));
      check_equal(dst, src, kBytes, "per_lane_post_wait");
      check_guards(buf, kBytes, "per_lane_post_wait");
    }
  });
}

// Combinations that require a scheduler change (must fail closed with emu::others_run).
void run_sched_block_arrive_wait() {
  constexpr size_t kBytes = 64;
  uint8_t* dst = shared_mem + kGuard;
  fill_source(global_src, kBytes, 400u);
  cuda::barrier<cuda::thread_scope_block> bar(32);
  emu::run_grid(1, 32, 8192, [&] {
    BlockGroup g{threadIdx.x, blockDim.x};
    cuda::memcpy_async(g, dst, global_src, kBytes, bar);
    bar.arrive_and_wait();
  });
}

void run_sched_producer_consumer() {
  constexpr size_t kBytes = 64;
  uint8_t* dst = shared_mem + kGuard;
  fill_source(global_src, kBytes, 401u);
  cuda::barrier<cuda::thread_scope_block> bar(1);
  // Run with CUDA_EMU_WARP_ORDER=descending so lane 1 runs before lane 0 and blocks in wait_parity.
  emu::run_grid(1, 32, 8192, [&] {
    if (threadIdx.x == 0) {
      cuda::memcpy_async(dst, global_src, kBytes, bar);
      (void)bar.arrive();
    } else if (threadIdx.x == 1) {
      bar.wait_parity(false);
    }
  });
}

void run_sched_device_blocks() {
  constexpr size_t kBytes = 64;
  uint8_t* dst = global_dst + kGuard;
  fill_source(global_src, kBytes, 402u);
  cuda::barrier<cuda::thread_scope_device> bar(2);
  emu::run_grid(2, 32, 0, [&] {
    if (threadIdx.x == 0) {
      if (blockIdx.x == 0) cuda::memcpy_async(dst, global_src, kBytes, bar);
      bar.arrive_and_wait();
    }
  });
}

}  // namespace

int main(int argc, char** argv) {
  emu::shared_region(shared_mem, sizeof shared_mem);
  if (argc == 2 && strcmp(argv[1], "sched_block_arrive_wait") == 0) {
    run_sched_block_arrive_wait();
    return 0;
  }
  if (argc == 2 && strcmp(argv[1], "sched_producer_consumer") == 0) {
    run_sched_producer_consumer();
    return 0;
  }
  if (argc == 2 && strcmp(argv[1], "sched_device_blocks") == 0) {
    run_sched_device_blocks();
    return 0;
  }

  test_arrive_then_wait<cuda::thread_scope_thread>("scope_thread_smem", true);
  test_arrive_then_wait<cuda::thread_scope_block>("scope_block_smem", true);
  test_arrive_then_wait<cuda::thread_scope_device>("scope_device_gmem", false);
  test_arrive_then_wait<cuda::thread_scope_system>("scope_system_gmem", false);
  test_overloads_and_guard_bytes();
  test_multiple_rounds();
  test_multi_lane_with_syncthreads();
  test_per_lane_private_barriers();

  puts("libcudacxx memcpy_async with cuda::barrier: all checks passed");
  return 0;
}
