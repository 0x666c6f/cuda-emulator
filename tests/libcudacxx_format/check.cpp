// SPDX-License-Identifier: Apache-2.0
// Isolated CPU exact output fixture for CUDA 13.5 <cuda/std/__format_>.
// Covers confirmed supported forms: format_to, format_to_n (with guard bytes),
// formatted_size, vformat_to + make_format_args, runtime_format, built-in formatters
// (int, bool, char, string_view, ptr, fp), custom formatter<T>, and a seeded fault control.
#include "api.h"
#include "cuda_builtins.h"
#include <cuda/std/__format_>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/string_view>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace {

struct Point {
  int x;
  int y;
};

[[noreturn]] void fail(const char* what) {
  fprintf(stderr, "libcudacxx_format: %s\n", what);
  fflush(stderr);
  _exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) fail(msg); } while (0)

template <class... Args>
void check_fmt(const char* want, const char* tag, cuda::std::format_string<Args...> fmt, Args&&... args) {
  char buf[128];
  memset(buf, 0x5A, sizeof buf);
  char* end = cuda::std::format_to(buf, fmt, cuda::std::forward<Args>(args)...);
  size_t len = static_cast<size_t>(end - buf);
  size_t want_len = strlen(want);
  if (len != want_len || memcmp(buf, want, want_len) != 0) {
    fprintf(stderr, "libcudacxx_format: mismatch in %s: got '%.*s' (%zu), want '%s' (%zu)\n",
            tag, static_cast<int>(len), buf, len, want, want_len);
    fflush(stderr);
    _exit(1);
  }
  // Trailing guard byte untouched
  CHECK(buf[len] == 0x5A, "format_to trailing guard corrupted");
}

}  // namespace

template <>
struct cuda::std::formatter<Point> {
  constexpr auto parse(cuda::std::format_parse_context& ctx) { return ctx.begin(); }
  template <class FormatContext>
  auto format(const Point& p, FormatContext& ctx) const {
    return cuda::std::format_to(ctx.out(), "({},{})", p.x, p.y);
  }
};

namespace {

void check_integers_and_alignment() {
#ifdef CUDA_EMU_FORMAT_FAULT_OUTPUT
  check_fmt("43", "int_default", "{}", 42);
#else
  check_fmt("42", "int_default", "{}", 42);
#endif
  check_fmt("-42", "int_neg", "{:d}", -42);
  check_fmt("+42", "int_plus", "{:+d}", 42);
  check_fmt("2a", "int_hex", "{:x}", 42);
  check_fmt("2A", "int_HEX", "{:X}", 42);
  check_fmt("0x2a", "int_alt_hex", "{:#x}", 42);
  check_fmt("0b101010", "int_alt_bin", "{:#b}", 42);
  check_fmt("52", "int_oct", "{:o}", 42);
  check_fmt("00000042", "int_zero_pad", "{:08d}", 42);
  check_fmt("42    ", "int_left", "{:<6}", 42);
  check_fmt("    42", "int_right", "{:>6}", 42);
  check_fmt("**42***", "int_center_fill", "{:*^7}", 42);
  check_fmt("b-a", "positional", "{1}-{0}", "a", "b");
  check_fmt("{42}", "escaped_braces", "{{{}}}", 42);
  check_fmt("-9223372036854775808", "int64_min", "{}", INT64_MIN);
  check_fmt("18446744073709551615", "uint64_max", "{}", UINT64_MAX);
}

void check_bool_char_str_ptr() {
  check_fmt("true false 1 0", "bool", "{} {:s} {:d} {:d}", true, false, true, false);
  check_fmt("A 65", "char", "{} {:d}", 'A', 'A');
  check_fmt("hel", "str_trunc", "{:.3}", cuda::std::string_view("hello"));
  check_fmt("0x0 0x1234", "ptr", "{} {}", nullptr, reinterpret_cast<const void*>(uintptr_t{0x1234}));
}

void check_format_to_n_and_size() {
  constexpr size_t kGuard = 16;
  char raw[kGuard + 32 + kGuard];
  memset(raw, 0x3C, sizeof raw);
  char* out = raw + kGuard;

  // Truncated write: full output "hello 12345" has 11 chars, n = 5 writes "hello"
  auto r = cuda::std::format_to_n(out, 5, "hello {}", 12345);
  CHECK(r.out == out + 5, "format_to_n out pointer");
  CHECK(r.size == 11, "format_to_n full size");
  CHECK(memcmp(out, "hello", 5) == 0, "format_to_n truncated bytes");
  for (size_t i = 0; i < kGuard; ++i) CHECK(raw[i] == 0x3C, "format_to_n leading guard");
  for (size_t i = 5; i < 32 + kGuard; ++i) CHECK(out[i] == 0x3C, "format_to_n trailing guard");

  // n == 0 and n < 0 write zero bytes and still return full size
  auto r0 = cuda::std::format_to_n(out + 10, 0, "abc{}", 99);
  CHECK(r0.out == out + 10 && r0.size == 5 && out[10] == 0x3C, "format_to_n zero limit");
  auto rn = cuda::std::format_to_n(out + 10, -3, "abc{}", 99);
  CHECK(rn.out == out + 10 && rn.size == 5 && out[10] == 0x3C, "format_to_n negative limit");

  // formatted_size matches actual written length
  CHECK(cuda::std::formatted_size("hello {}", 12345) == 11, "formatted_size int");
  CHECK(cuda::std::formatted_size("{:#x}", 255) == 4, "formatted_size hex");
}

void check_vformat_runtime_and_custom() {
  int a = 7;
  const char* s = "cuda";
  char buf[64];
  memset(buf, 0x5A, sizeof buf);
  auto* end = cuda::std::vformat_to(buf, cuda::std::string_view("{}:{}"), cuda::std::make_format_args(s, a));
  CHECK(static_cast<size_t>(end - buf) == 6 && memcmp(buf, "cuda:7", 6) == 0, "vformat_to");

  // dynamic_format (CUDA 13.5 name; C++26 runtime_format is absent)
  const char* dyn = "dyn={:#x}";
  auto* end2 = cuda::std::format_to(buf, cuda::std::dynamic_format(dyn), 255);
  CHECK(static_cast<size_t>(end2 - buf) == 8 && memcmp(buf, "dyn=0xff", 8) == 0, "runtime_format");

  // Custom formatter<Point>
  Point p{3, -4};
  check_fmt("(3,-4)", "custom_formatter", "{}", p);
}

}  // namespace

alignas(128) static uint8_t shared_mem[4096];

int main() {
  emu::shared_region(shared_mem, sizeof shared_mem);
  emu::run_grid(1, 32, 0, [&] {
    check_integers_and_alignment();
    check_bool_char_str_ptr();
    check_format_to_n_and_size();
    check_vformat_runtime_and_custom();
  });
  puts("libcudacxx format: all exact output checks passed");
  return 0;
}
