// SPDX-License-Identifier: Apache-2.0
#include "cases.h"
#include "cuda_builtins.h"
#include "api.h"

#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <output.bin>\n", argv[0]);
    return 1;
  }

  emu::require_build();
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);

  using namespace pcg_constexpr_copy;
  std::vector<uint64_t> out(kTotalWords, 0ull);

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0) {
      run_all(out.data());
    }
  });

  for (uint32_t i = 0; i < kConstexprWords; ++i) {
    if (out[i] != kCompileTimeWords[i]) {
      std::fprintf(stderr, "CONSTEXPR_MISMATCH at word %u\n", i);
      return 10;
    }
  }

  FILE* f = std::fopen(argv[1], "wb");
  if (!f || std::fwrite(out.data(), sizeof(uint64_t), out.size(), f) != out.size()) {
    std::perror("write");
    if (f) std::fclose(f);
    return 2;
  }
  std::fclose(f);
  return 0;
}
