// SPDX-License-Identifier: Apache-2.0
#include "captured_codes.h"
#include "cuda_emu.h"
#include <cstdio>
#include <cstring>
#include <type_traits>

static_assert(std::is_same_v<decltype(&cudaGetErrorName), const char *(*)(cudaError_t)>);
static_assert(std::is_same_v<decltype(&cudaGetErrorString), const char *(*)(cudaError_t)>);

struct TextPair {
  const char *name;
  const char *description;
};

static TextPair lookup(int code) {
  const auto status = static_cast<cudaError_t>(code);
  return {cudaGetErrorName(status), cudaGetErrorString(status)};
}

static void write_text(const char *text) {
  const auto length = text ? std::strlen(text) : 0;
  std::printf("\t%d\t%zu\t", text == nullptr, length);
  for (size_t i = 0; i < length; ++i) {
    std::printf("%02x", unsigned(static_cast<unsigned char>(text[i])));
  }
}

static void write_row(int code, TextPair pair) {
  std::printf("%d", code);
  write_text(pair.name);
  write_text(pair.description);
  std::putchar('\n');
}

int main(int argc, char **argv) {
  constexpr int enum_range = 1 << 14;
  if (argc == 2 && std::strcmp(argv[1], "--host") == 0) {
    for (int code = 0; code < enum_range; ++code) write_row(code, lookup(code));
    return 0;
  }
  const bool unmeasured = argc == 2 && std::strcmp(argv[1], "--unmeasured") == 0;
  if (argc != 1 && !unmeasured) return 2;
  constexpr unsigned count = sizeof(captured_codes) / sizeof(captured_codes[0]);
  TextPair captured[count]{};
  alignas(64) unsigned char shared[4096]{};
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(dim3((count + 31) / 32), dim3(32), 0, [&] {
    const unsigned lane = emu::B.idx.x * 32 + emu::B.cur->tid.x;
    if (lane < count) captured[lane] = lookup(unmeasured ? 11 : captured_codes[lane]);
  });
  std::puts("code\tname_null\tname_length\tname_hex\tstring_null\tstring_length\tstring_hex");
  for (unsigned i = 0; i < count; ++i) write_row(captured_codes[i], captured[i]);
}
