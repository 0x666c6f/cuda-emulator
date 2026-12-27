/* Synthetic row RMS normalization on the standalone emulator. The caller supplies
 * guarded weights, input and (only when separate) output, in that order. Return
 * every byte of those buffers after one grid. No reference data enters here. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "api.h"
#include "cuda_builtins.h"

namespace {
static_assert(sizeof(float) == 4, "fixture requires FP32");
constexpr unsigned kThreads = 256, kWarps = kThreads / 32;
constexpr size_t kGuard = 128;
constexpr size_t kShared = kWarps * sizeof(float);
alignas(128) thread_local float partial[kWarps + 4096 / sizeof(float)];

__global__ void norm(const float* x, const uint16_t* weights, float* y, unsigned width, unsigned reduce_width) {
  const unsigned t = threadIdx.x, row = blockIdx.x * width;
  float sum = 0.0f;
  for (unsigned i = t; i < reduce_width; i += blockDim.x) {
    const float v = x[row + i];
    sum = __fmaf_rn(v, v, sum);
  }
  for (unsigned mask = 16; mask; mask >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, mask));
  if (t % 32 == 0) partial[t / 32] = sum;
  __syncthreads();

  if (t == 0) {
    float total = 0.0f;
    for (unsigned w = 0; w < kWarps; ++w) total = __fadd_rn(total, partial[w]);
    partial[0] = 1.0f / sqrtf(__fadd_rn(total / width, 1e-5f));
  }
  __syncthreads();

  // All reduction reads are complete. Each column has a single reader/writer even when x == y.
  for (unsigned i = t; i < width; i += blockDim.x) {
    const float weight = __uint_as_float(uint32_t(__ldg(weights + i)) << 16);
    y[row + i] = __fmul_rn(__fmul_rn(x[row + i], partial[0]), weight);
  }
}

template <typename T>
bool transfer(FILE* stream, std::vector<T>& buffer) {
  const size_t count = buffer.size();
  return (stream == stdin ? fread(buffer.data(), sizeof(T), count, stream)
                          : fwrite(buffer.data(), sizeof(T), count, stream)) == count;
}

int fail(const char* reason) {
  fprintf(stderr, "vision_norms: %s\n", reason);
  return 2;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return fail("expected SHAPE LAYOUT MODE");
  struct Shape {
    const char* name;
    unsigned rows, width;
  };
  constexpr Shape cases[] = {{"1x8", 1, 8}, {"3x200", 3, 200}, {"500x256", 500, 256}, {"77x2048", 77, 2048}};
  const Shape* shape = nullptr;
  for (const auto& c : cases)
    if (!strcmp(argv[1], c.name)) shape = &c;
  if (!shape) return fail("unknown shape");
  const unsigned rows = shape->rows, width = shape->width;
  const bool alias = !strcmp(argv[2], "in-place");
  if (!alias && strcmp(argv[2], "separate")) return fail("unknown layout");
  const bool omit = !strcmp(argv[3], "wrong-output"), corrupt = !strcmp(argv[3], "guard");
  if (!omit && !corrupt && strcmp(argv[3], "clean")) return fail("unknown mode");
  if (omit && width <= kThreads) return fail("wrong-output needs multiple strides");

  constexpr size_t pad = kGuard / sizeof(float), weight_pad = kGuard / sizeof(uint16_t);
  std::vector<uint16_t> weights(width + 2 * weight_pad);
  std::vector<float> x(rows * width + 2 * pad), separate(alias ? 0 : x.size());
  if (!transfer(stdin, weights) || !transfer(stdin, x) || (!alias && !transfer(stdin, separate)) ||
      fgetc(stdin) != EOF || ferror(stdin))
    return fail("invalid input length or read error");

  float* y = (alias ? x : separate).data() + pad;
  emu::require_build();
  emu::shared_region(partial, sizeof partial);
  emu::weights(weights.data() + weight_pad, width * sizeof(uint16_t));
  emu::run_grid(rows, kThreads, kShared, [&] {
    norm(x.data() + pad, weights.data() + weight_pad, y, width, omit ? width - kThreads : width);
    // One lane flips a bit in the allocated trailing guard, leaving every result unchanged.
    if (corrupt && blockIdx.x == rows - 1 && threadIdx.x == 0)
      y[rows * width] = __uint_as_float(__float_as_uint(y[rows * width]) ^ 1u);
  });

  if (!transfer(stdout, weights) || !transfer(stdout, x) || (!alias && !transfer(stdout, separate)) ||
      fflush(stdout) != 0)
    return fail("write error");
  return 0;
}
