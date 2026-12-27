/* One synthetic linear layer. Read and return all three guarded buffers.
 * The checker alone has the expected output. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr unsigned rows = 127, n = 24, k = 40;
constexpr size_t guard = 128;
alignas(128) thread_local uint8_t shared[4096];  // Emulator guard for zero shared bytes.
static_assert(sizeof(float) == 4, "requires FP32");

__global__ void product(const float* x, const uint16_t* w, float* y, bool add) {
  const unsigned row = blockIdx.x, col = threadIdx.x;
  if (col >= n) return;
  float sum = 0.0f;
  for (unsigned j = 0; j < k; ++j) {
    const float weight = __uint_as_float(uint32_t(__ldg(w + col * k + j)) << 16);
    sum = __fmaf_rn(x[row * k + j], weight, sum);
  }
  const unsigned i = row * n + col;
  y[i] = add ? __fadd_rn(sum, y[i]) : sum;
}

template <typename T>
bool transfer(FILE* stream, std::vector<T>& buffer) {
  const size_t count = buffer.size();
  return (stream == stdin ? fread(buffer.data(), sizeof(T), count, stream)
                          : fwrite(buffer.data(), sizeof(T), count, stream)) == count;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool prefix = !strcmp(argv[1], "prefix");
  const bool add = !strcmp(argv[2], "ADD");
  const bool omit = !strcmp(argv[2], "omit-residual");
  if ((!prefix && strcmp(argv[1], "full")) || (omit && !prefix) ||
      (!add && !omit && strcmp(argv[2], "NONE")))
    return 2;

  const unsigned active = prefix ? (rows + 2) / 3 : rows;
  constexpr size_t pad = guard / sizeof(float), wpad = guard / sizeof(uint16_t);
  std::vector<float> x(active * k + 2 * pad), y(rows * n + 2 * pad);
  std::vector<uint16_t> w(n * k + 2 * wpad);
  if (!transfer(stdin, x) || !transfer(stdin, w) || !transfer(stdin, y) ||
      fgetc(stdin) != EOF || ferror(stdin))
    return 2;

  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  emu::weights(w.data() + wpad, n * k * sizeof(uint16_t));
  emu::run_grid(active, 32, 0, [&] {
    product(x.data() + pad, w.data() + wpad, y.data() + pad, add);
  });

  if (!transfer(stdout, x) || !transfer(stdout, w) || !transfer(stdout, y) || fflush(stdout))
    return 2;
  return 0;
}
