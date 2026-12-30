// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include <launch_ex.h>
#include <runtime_state.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

static void mark(unsigned* writes) {
  writes[emu::thread_number(*emu::B.cur)] += unsigned(emu::B.sm_size) + 1;
}

static void ordered(std::uint32_t first, std::uint32_t second, std::uint64_t wide,
                    std::uint64_t* output) {
  const auto lane = emu::B.cur->tid.x;
  output[lane] = wide + 100 * first + second + lane;
}

static bool check(const char* label, dim3 grid, dim3 block, size_t shared = 0,
                  bool expected_dispatch = false, bool seed_status = false) {
  std::array<unsigned, 1026> writes{};
  writes.front() = writes.back() = 0xabcdefu;
  auto* output = writes.data() + 1;
  void* args[] = {&output};
  const auto binding = emu::bind_basic_launch(&mark);
  const auto actual = cudaLaunchKernel(reinterpret_cast<const void*>(&mark), grid, block,
                                       args, shared, nullptr);
  const auto peek = emu::rt::peek_last_error();
  const auto take = emu::rt::take_last_error();
  const auto clear = emu::rt::peek_last_error();
  const auto sync = cudaDeviceSynchronize();
  std::printf("%s basic %d %d %d %d %d\n", label,
              int(seed_status ? cudaErrorInvalidConfiguration : actual),
              int(peek), int(take), int(clear), int(sync));
  if (writes.front() != 0xabcdefu || writes.back() != 0xabcdefu) return false;
  for (unsigned lane = 0; lane < 1024; ++lane)
    if (output[lane] != (expected_dispatch && lane < block.x * block.y * block.z ? shared + 1 : 0)) return false;
  return true;
}

static int check_arguments(bool wrong_order, bool typed = false) {
  std::uint32_t first = 7, second = 19;
  std::uint64_t wide = 0x123456789abcdef0ull;
  std::array<std::uint64_t, 34> slots{};
  slots.front() = slots.back() = UINT64_MAX;
  auto* output = slots.data() + 1;
  void* args[] = {wrong_order ? &second : &first, wrong_order ? &first : &second, &wide, &output};
  const auto launch = [&] {
    if (typed) return cudaLaunchKernel(&ordered, 1, 32, args);
    const auto binding = emu::bind_basic_launch(&ordered);
    return cudaLaunchKernel(reinterpret_cast<const void*>(&ordered), 1, 32, args, 0, nullptr);
  };
  if (launch() || cudaDeviceSynchronize() || slots.front() != UINT64_MAX || slots.back() != UINT64_MAX)
    return 4;
  for (unsigned lane = 0; lane < 32; ++lane) {
    if (output[lane] != wide + 719 + lane) {
      std::fprintf(stderr, "argument order mismatch at lane %u\n", lane);
      return 5;
    }
  }
  std::puts("32 lanes received three ordered values and the output pointer. Both guards were preserved.");
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--arguments") == 0) return check_arguments(false);
  if (argc == 2 && std::strcmp(argv[1], "--typed") == 0) return check_arguments(false, true);
  if (argc == 2 && std::strcmp(argv[1], "--wrong-order") == 0) return check_arguments(true);
  const bool wrong_status = argc == 2 && std::strcmp(argv[1], "--wrong-status") == 0;
  if (argc != 1 && !wrong_status) return 2;
  bool pass = true;
  pass &= check("single", 1, 1, 0, true);
  pass &= check("partial", 1, 31, 0, true);
  pass &= check("warp", 1, 32, 0, true);
  pass &= check("block-max", 1, 1024, 0, true);
  pass &= check("product-max", 1, {8, 8, 16}, 0, true);
  pass &= check("z-max", 1, {1, 1, 64}, 0, true);
  pass &= check("grid-x-zero", 0, 32, 0, false, wrong_status);
  pass &= check("grid-y-zero", {1, 0, 1}, 32);
  pass &= check("grid-z-zero", {1, 1, 0}, 32);
  pass &= check("grid-x", {0x80000000u, 1, 1}, 32);
  pass &= check("grid-y", {1, 65536, 1}, 32);
  pass &= check("grid-z", {1, 1, 65536}, 32);
  pass &= check("block-x-zero", 1, 0);
  pass &= check("block-y-zero", 1, {1, 0, 1});
  pass &= check("block-z-zero", 1, {1, 1, 0});
  pass &= check("block-x", 1, 1025);
  pass &= check("block-y", 1, {1, 1025, 1});
  pass &= check("block-z", 1, {1, 1, 65});
  pass &= check("block-product", 1, {33, 32, 1});
  pass &= check("smem-max", 1, 32, 49152, true);
  pass &= check("smem-over", 1, 32, 49153);
  pass &= check("optin-before", 1, 32, 101376);
  return pass ? 0 : 3;
}
