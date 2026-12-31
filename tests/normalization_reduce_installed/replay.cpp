#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "api.h"
#include "cuda_builtins.h"

struct Trace { float lane[256], warp[8], total, arg, root, r; };
static_assert(sizeof(Trace) == 268 * sizeof(float));
alignas(128) static float shared_data[2048 + 8 + 1024];
static Trace* results;
static bool reverse_order;
#include "translated.h"

int main(int argc, char** argv) {
  if (argc != 5 || std::fegetround() != FE_TONEAREST) return 1;
  const int width = std::atoi(argv[1]);
  const int rows = std::atoi(argv[2]);
  const int mode = std::atoi(argv[3]);
  reverse_order = std::strcmp(argv[4], "reverse") == 0;
  if ((width != 256 && width != 512 && width != 1024 && width != 2048) ||
      rows < 1 || rows > 32 || (mode != 0 && mode != 1) ||
      (!reverse_order && std::strcmp(argv[4], "forward") != 0)) return 2;

  std::vector<float> input(width * rows);
  if (std::fread(input.data(), sizeof(float), input.size(), stdin) != input.size() ||
      std::getchar() != EOF) return 3;
  std::vector<uint16_t> output(input.size(), 0x7fff), weight(width, 0x3f80);
  std::vector<Trace> traces(rows);
  results = traces.data();
  RedP params{input.data(), output.data(), weight.data(), 1.e-6f,
              static_cast<uint32_t>(width), 1, 0};
  emu::require_build();
  emu::shared_region(shared_data, sizeof(shared_data));
  emu::run_grid(rows, 256, 4 * (width + 8), [=] {
    if (mode) fused_reduce(params);
    else k_expert_reduce(params);
  });
  return std::fwrite(results, sizeof(Trace), rows, stdout) != traces.size() ||
         std::fwrite(output.data(), sizeof(uint16_t), output.size(), stdout) != output.size() ||
         std::fflush(stdout);
}
