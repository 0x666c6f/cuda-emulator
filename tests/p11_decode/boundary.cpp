// SPDX-License-Identifier: Apache-2.0
// Standalone fragments only. No kernel, shared memory, scheduling or cache.
#include "cuda_emu.h"
#include "in_range.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
struct Shape {
  uint32_t rows, start_position;
  const uint16_t* u;
  float* rec;
  static constexpr uint32_t dk = 128, dv = 64, nh = 3, qd = 3072, kd = 9216, ch = 16896, width = 18432, rech = 708;
};
constexpr uint32_t kRunRows = 32, kRunChunk = 16, kRunNh = 3;

template <class T>
uint32_t offset(const void* line, const std::vector<T>& region) {
  const uintptr_t address = (uintptr_t)line, begin = (uintptr_t)region.data();
  if (address < begin || address - begin >= region.size() * sizeof(T) || (address - begin) % sizeof(T))
    emu::stop("invalid P11 prefetch");
  return uint32_t(address - begin);
}

void hints(uint32_t rows, uint32_t start, bool fault) {
  if (rows < 16 || rows > 70) emu::stop("outside P11 geometry");
  std::vector<uint16_t> inputs(rows * Shape::width);
  std::vector<float> records(24 * rows * Shape::rech);
  const Shape p{rows, start, inputs.data(), records.data()};
  for (uint32_t hh = 0; hh < 24; ++hh)
    for (uint32_t row0 : {0u, 32u})
      for (uint32_t warp = 4; warp < 8; ++warp)
        for (uint32_t lane = 0; lane < 32; ++lane) {
          auto hint = [&](const void* line, uint32_t c, uint32_t k) {
            uint32_t b = k == 3 ? offset(line, records) : offset(line, inputs);
            if (fault && k == 1) b -= 128;  // lose the second half of a vector
            const uint32_t event[] = {hh, row0, warp, lane, c, b};
            if (fwrite(event, sizeof(event), 1, stdout) != 1) std::exit(2);
          };
#include "ahead.inc"
        }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 4) {
    hints(std::strtoul(argv[1], nullptr, 10), std::strtoul(argv[2], nullptr, 10), *argv[3] == '1');
  } else if (argc == 2) {
    using in_range::rcp_in_range;
    using in_range::sqrt_in_range;
    if (*argv[1] == '!') {
      std::vector<uint16_t> v(1);
      offset(v.data() + 1, v);
      return 2;
    }
    const float ss[] = {in_range::number(std::strtoul(argv[1], nullptr, 16))};
    const int t = 0;
    float rinv[1];
#include "norm.inc"
    printf("%08x\n", in_range::bits(rinv[0]));
  } else {
    return 2;
  }
}
