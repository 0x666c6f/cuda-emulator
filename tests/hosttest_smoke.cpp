#include <cfenv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

#define CUDA_EMU_MAKE_UINT4
#include "cuda_builtins.h"
#include "cuda_fp16.h"
#include "fsub_rn.h"
#include "mma_exact.h"
#include "mxf4_emu.h"
#include "ptx_traps.h"

extern "C" uint32_t emu_div(uint32_t, uint32_t);

thread_local int p1::emu_rounding = 0;

namespace {

alignas(128) thread_local uint32_t shared_words[2048];
alignas(16) const uint32_t input[32] = {0x11223344u, 0x55667788u};

void check(bool pass, const char* message) {
  if (!pass) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

void division_under_downward_rounding() {
  std::fenv_t saved;
  const int original = std::fegetround();
  check(original >= 0 && std::fegetenv(&saved) == 0, "cannot save floating-point environment");

  // A host division rounds 1/3 down by one ULP here. emu_div must still round to nearest.
  const bool downward = std::fesetround(FE_DOWNWARD) == 0 && std::fegetround() == FE_DOWNWARD;
  const volatile uint32_t one = 0x3F800000u;
  const volatile uint32_t three = 0x40400000u;
  const uint32_t got = downward ? emu_div(one, three) : 0u;
  const int after = std::fegetround();

  // check() exits on failure, so restore the full environment before reporting any failure.
  check(std::fesetenv(&saved) == 0 && std::fegetround() == original, "cannot restore floating-point environment");
  check(downward, "cannot set FE_DOWNWARD");
  check(after == FE_DOWNWARD, "emu_div changed the host rounding mode");
  if (got != 0x3EAAAAABu) {
    std::fprintf(stderr, "emu_div(1, 3) under FE_DOWNWARD expected 0x3eaaaaab, got 0x%08x\n", unsigned(got));
    std::exit(1);
  }
}

void scalar() {
  division_under_downward_rounding();
  const float value = 1.0f + 0x1p-12f;
  const float correction = -(1.0f + 0x1p-11f);
  check(__fmaf_rn(value, value, correction) == 0x1p-24f, "FMA must round once");
  check(__fadd_rn(__fmul_rn(value, value), correction) == 0.0f, "multiply then add must round twice");
  check(__fsub_rn(1.0f, 0x1p-25f) == 1.0f, "subtraction ties round to even");
  check(emu::bits<uint32_t>(__fsub_rn(-0.0f, 0.0f)) == 0x80000000u, "subtraction lost the sign of zero");
  check(emu::bits<uint32_t>(__fdiv_rn(5.0f, 3.0f)) == 0x3FD55555u, "division must round once, not multiply by reciprocal");
  check(emu_div(0x00FFFFFFu, 0x40000000u) == 0x00800000u, "division subnormal-to-normal tie");
  check(emu_div(0x80000000u, 0x3F800000u) == 0x80000000u, "division lost the sign of zero");
  check(emu_div(0xBF800000u, 0x00000000u) == 0xFF800000u, "division by zero lost sign of infinity");
  check(emu_div(0x80000000u, 0x00000000u) == 0x7FFFFFFFu, "zero over zero must return canonical NaN");
  check(emu_div(0x7F800000u, 0x7F800000u) == 0x7FFFFFFFu, "infinity over infinity must return canonical NaN");
  check(emu_div(0xFF800001u, 0x3F800000u) == 0x7FFFFFFFu, "division must not keep the sign of a NaN");
  check(emu_div(0x3F800000u, 0x80000000u) == 0xFF800000u, "division lost the sign of the divisor");
  check(emu_div(0x3FC00004u, 0x3FC00000u) == 0x3F800003u, "division lost the remainder");
  check(emu_div(0x00000001u, 0x3FFFFFFFu) == 0x00000001u, "division lost what underflow shifts out");
  check(emu_div(0x00000001u, 0x40000000u) == 0x00000000u, "a division tie must go to even");
  check(emu_div(0x00000001u, 0x00000001u) == 0x3F800000u, "division flushed subnormal operands");
  check(emu_div(0x7F7FFFFFu, 0x3F7FFFFFu) == 0x7F800000u, "division must overflow to infinity");
  check(__float2int_rn(2.5f) == 2, "integer ties round to even");
  check(__half_as_ushort(__float2half_rn(0x1p-24f)) == 1, "FP16 subnormal underflowed");
  check(emu::bits<uint32_t>(__half2float(__ushort_as_half(0x8000))) == 0x80000000u, "FP16 negative zero lost its sign");
}

void grid() {
  static_assert(sizeof(uint4) == 16 && alignof(uint4) == 16, "uint4 size and alignment");
  const uint4 zero = make_uint4(0, 0, 0, 0);
  check(!(zero.x | zero.y | zero.z | zero.w), "make_uint4 failed to zero a masked load");
  const uint32_t pairs[] = {0x80000000u, 0x3c00bc00u, 0xffffffffu, 0x00018001u};
  const uint4 packed = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
  check(packed.x == pairs[0] && packed.y == pairs[1] && packed.z == pairs[2] && packed.w == pairs[3] &&
            !std::memcmp(&packed, pairs, sizeof packed), "make_uint4 changed the packed word order");

  constexpr uint32_t lanes = 64;
  for (uint64_t seed : {1ull, 2ull, 0x9E3779B97F4A7C15ull}) {
    emu::B.rng = seed;
    emu::run_grid(2, lanes, lanes * sizeof(uint32_t), [] {
      const uint32_t lane = threadIdx.x;
      shared_words[lane] = blockIdx.x * lanes + lane;
      __syncthreads();
      check(shared_words[lane ^ 32u] == blockIdx.x * lanes + (lane ^ 32u), "block barrier did not publish the other warp");
      check(__shfl_xor_sync(0xFFFFFFFFu, lane, 1) == (lane ^ 1u), "shuffle chose the wrong lane");
      check(__ballot_sync(0xFFFFFFFFu, (lane & 1u) != 0) == 0xAAAAAAAAu, "ballot chose the wrong lanes");
      __syncthreads();
      if (lane == 0) {
        emu::copy_async(&shared_words[0], &input[0], 4);
        emu::copies_commit();
        emu::copy_async(&shared_words[1], &input[1], 4);
        emu::copies_commit();
        check(shared_words[0] == 0xA5A5A5A5u && shared_words[1] == 0xA5A5A5A5u, "async copy skipped the pending pattern");
        emu::copies_wait<1>();
        check(shared_words[0] == input[0] && shared_words[1] == 0xA5A5A5A5u, "wait_group 1 published the wrong group");
        emu::copies_wait<0>();
      }
      __syncthreads();
      check(shared_words[1] == input[1], "the last async group did not arrive");
    });
  }
}

void meet() { __syncthreads(); }

/* Barriers that all threads share: in a loop, behind the same condition, in a function called from two places, two on
 * one line. After each, a thread reads what the other warp wrote before it. */
void barriers() {
  for (uint64_t seed = 1; seed <= 16; ++seed) {
    emu::B.rng = seed;
    emu::run_grid(3, 64, 64 * sizeof(uint32_t), [] {
      const uint32_t lane = threadIdx.x;
      uint32_t step = 0;
      const auto put = [&] { shared_words[lane] = 1000 * blockIdx.x + 100 * ++step + lane; };
      const auto get = [&] {
        check(shared_words[lane ^ 32u] == 1000 * blockIdx.x + 100 * step + (lane ^ 32u), "a common barrier did not order the warps");
      };
      for (uint32_t round = 0; round < 3; ++round) {
        put();
        __syncthreads();
        get();
        __syncthreads();
      }
      put();
      if (blockIdx.x == 1) __syncthreads();
      else meet();
      get();
      __syncthreads(); __syncthreads();
      put();
      lane < 32 ? meet() : meet();
      get();
    });
  }
}

void tensor() {
  emu::run_grid(1, 32, 32 * 16, [] {
    const uint32_t lane = threadIdx.x;
    for (uint32_t word = 0; word < 4; ++word) shared_words[4 * lane + word] = 4 * lane + word;
    __syncthreads();
    uint32_t registers[4];
    emu::ldmatrix_x4(registers, &shared_words[4 * lane]);
    for (uint32_t matrix = 0; matrix < 4; ++matrix)
      check(registers[matrix] == 4 * (8 * matrix + lane / 4) + lane % 4, "ldmatrix chose the wrong fragment word");

    const uint32_t fp16_a[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
    const uint32_t fp16_b[2] = {0x40004000u, 0x40004000u};
    float fp16_out[4] = {1, 1, 1, 1};
    emu::mma_fp16(fp16_out, fp16_a, fp16_b);
    for (float value : fp16_out) check(value == 33.0f, "FP16 matrix instruction gave the wrong dot product");

    // Two products +2^30 and -2^30 cancel without losing the FP32 bias.
    const uint32_t pair = lane % 4 == 0 ? 0xF8007800u : 0u;
    const uint32_t a[4] = {pair, pair, 0, 0}, b[2] = {0x78007800u, 0};
    float out[4] = {0x1p-30f, 0x1p-30f, 0x1p-30f, 0x1p-30f};
    emu::mma_exact::fp16(out, a, b);
    for (float value : out) check(value == 0x1p-30f, "exact FP16 lost the bias");
    const uint32_t ones[4] = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    for (float& value : out) value = 99;
    emu::mma_exact::mma_bf16(out, ones, ones[0], 0);
    for (float value : out) check(value == 8, "BF16 used the old destination");
    emu::mma_exact::mma_bf16_acc(out, ones, 0, ones[0]);
    for (float value : out) check(value == 16, "BF16 lost the accumulator");

    const uint32_t fp4_a[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
    const uint32_t fp4_b[2] = {0x44444444u, 0x44444444u};
    float fp4_out[4] = {1, 1, 1, 1};
    p1::mma_mxf4_fragments<0, 0, 0, 0>(fp4_out, fp4_a, fp4_b, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    for (float value : fp4_out) check(value == 129.0f, "MXFP4 matrix instruction gave the wrong dot product");
  });
}

/* The process ends at a bad row, so each one has a process of its own. */
void bad_row(uint32_t thread, uint32_t word, uint64_t seed) {
  int ends[2];
  check(pipe(ends) == 0, "no pipe");
  const pid_t child = fork();
  check(child >= 0, "no child process");
  if (child == 0) {
    dup2(ends[1], STDERR_FILENO);
    close(ends[0]);
    close(ends[1]);
    emu::B.rng = seed;
    emu::run_grid(1, 64, 64 * 16, [=] {
      uint32_t registers[4];
      emu::ldmatrix_x4(registers, &shared_words[threadIdx.x == thread ? word : 4 * threadIdx.x]);
    });
    _exit(0);
  }
  close(ends[1]);
  std::string output;
  char part[256];
  for (ssize_t n; (n = read(ends[0], part, sizeof part)) > 0;) output.append(part, n);
  close(ends[0]);
  int status = 0;
  check(waitpid(child, &status, 0) == child, "the child process was lost");
  check(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "ldmatrix took a bad row");
  char lane[64];
  std::snprintf(lane, sizeof lane, "thread %u, warp %u, lane %u)", thread, thread / 32, thread % 32);
  check(output.find("cuda_emu: ldmatrix: a row is outside shared memory or not aligned (") != std::string::npos &&
            output.find(lane) != std::string::npos,
        "ldmatrix did not name the lane of the bad row");
}

void bad_rows() {
  for (uint64_t seed : {1ull, 2ull, 0x9E3779B97F4A7C15ull})
    for (uint32_t thread : {0u, 13u, 45u}) {
      bad_row(thread, 4 * thread + 1, seed);  // not aligned
      bad_row(thread, 64 * 4, seed);          // past the block's shared memory
    }
}

void expect_rejection(const char* mode) {
  if (std::strcmp(mode, "block_host") == 0) return __syncthreads();
  emu::run_grid(1, 64, 32 * sizeof(uint32_t), [mode] {
    if (std::strcmp(mode, "block_callback") == 0) {
      emu::warp_op([](emu::Lane* const*) { __syncthreads(); }, nullptr, 0);
      return;
    }
    if (std::strcmp(mode, "partial_barrier") == 0 && threadIdx.x < 32) __syncthreads();
    const uint32_t lane = threadIdx.x;
    if (std::strcmp(mode, "split_barrier") == 0) {
      if (lane < 32) __syncthreads();
      else __syncthreads();
    }
    if (std::strcmp(mode, "split_warp") == 0) lane % 2 ? __syncthreads() : __syncthreads();
    if (std::strcmp(mode, "one_lane_barrier") == 0) {
      __syncthreads();
      if (lane == 63) __syncthreads();
      else __syncthreads();
    }
    if (std::strcmp(mode, "skipped_barrier") == 0) {  // one warp is a barrier ahead, and the counts are the same
      if (lane < 32) __syncthreads();
      __syncthreads();
      if (lane >= 32) __syncthreads();
    }
    if (std::strcmp(mode, "called_barrier") == 0) {
      if (lane < 32) meet();
      else __syncthreads();
    }
    if (std::strcmp(mode, "divergent_warp") == 0) {
      if (threadIdx.x % 2 == 0) (void)__shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1);
      else (void)__ballot_sync(0xFFFFFFFFu, true);
    }
    if (std::strcmp(mode, "unwaited_copy") == 0 && threadIdx.x == 0) emu::copy_async(shared_words, input, 4);
    if (std::strcmp(mode, "shared_overrun") == 0 && threadIdx.x == 0) shared_words[32] = 0;
    if (std::strcmp(mode, "plain_ptx") == 0) asm("unsupported");
    if (std::strcmp(mode, "volatile_ptx") == 0) asm volatile("unsupported");
  });
}

}  // namespace

int main(int argc, char** argv) {
  check(argc == 2, "supply one test mode");
  const char* mode = argv[1];
  emu::shared_region(shared_words, sizeof shared_words);
  if (std::strcmp(mode, "scalar") == 0) scalar();
  else if (std::strcmp(mode, "grid") == 0) grid();
  else if (std::strcmp(mode, "barriers") == 0) barriers();
  else if (std::strcmp(mode, "tensor") == 0) {
    tensor();
    bad_rows();
  }
  else expect_rejection(mode);
}
