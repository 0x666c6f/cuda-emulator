// Two rows of Sparkplug's k_expert_reduce as a GB10 wrote them, against its steps on the emulator. See README.md.
//   check ROWS once     sq = fma(acc, acc, sq): every word of out is the device's
//   check ROWS twice    sq += round(acc * acc): one word of each row is another one, the word that this emulator gave before
#include "api.h"
#include "cuda_builtins.h"

#include <fstream>
#include <sstream>
#include <string>

namespace {
constexpr uint32_t kThreads = 256, kLat = 768;
alignas(128) thread_local float sum_s[kLat + 8 + 1024];  // and the emulator's guard

uint16_t to_bf16(float x) {
  const uint32_t b = __float_as_uint(x);
  return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

// The kernel's steps from the sums of the slots on, in its order. `once`: how its line 943 rounds.
void k_reduce(const float* sums, const uint16_t* weight, uint16_t* out, float eps, bool once) {
  const uint32_t tid = threadIdx.x;
  float* part = sum_s + kLat;
  float sq = 0.0f;
  for (uint32_t j = tid; j < kLat; j += kThreads) {
    const float acc = sum_s[j] = sums[j];
    sq = once ? __fmaf_rn(acc, acc, sq) : __fadd_rn(sq, __fmul_rn(acc, acc));
  }
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  if ((tid & 31u) == 0) part[tid >> 5] = sq;
  __syncthreads();
  float ms = 0.0f;
  for (uint32_t w = 0; w < 8u; w++) ms += part[w];
  const float r = 1.0f / sqrtf(ms / (float)kLat + eps);
  for (uint32_t j = tid; j < kLat; j += kThreads) out[j] = to_bf16(sum_s[j] * r * __uint_as_float((uint32_t)weight[j] << 16));
}

struct Moved {
  const char* row;
  uint32_t column;
  uint16_t device, twice;
};
constexpr Moved kMoved[] = {{"w25_prefill_ring_row_109", 686, 0x3E0F, 0x3E10}, {"mxfp4_moe_row_15", 309, 0x3CBE, 0x3CBF}};

template <class T>
std::vector<T> words(std::istringstream& line) {
  std::vector<T> v;
  for (std::string w; line >> w;) v.push_back(emu::bits<T>((std::conditional_t<sizeof(T) == 4, uint32_t, uint16_t>)std::stoul(w, nullptr, 16)));
  if (v.size() != kLat) emu::stop("a line of another length");
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  const std::string way = argc == 3 ? argv[2] : "";
  if (way != "once" && way != "twice") return fprintf(stderr, "check ROWS once|twice\n"), 2;
  std::ifstream file(argv[1]);
  std::vector<uint16_t> weight;
  std::vector<float> sums;
  uint32_t rows = 0, wrong = 0;
  for (std::string text; std::getline(file, text);) {
    std::istringstream line(text);
    std::string kind, name;
    line >> kind;
    if (kind == "#") continue;
    if (kind == "weight") { weight = words<uint16_t>(line); continue; }
    line >> name;
    if (kind == "sums") { sums = words<float>(line); continue; }
    const std::vector<uint16_t> device = words<uint16_t>(line);
    if (rows == 2 || name != kMoved[rows].row || weight.empty() || sums.empty()) return fprintf(stderr, "another file\n"), 2;
    const Moved& m = kMoved[rows++];
    std::vector<uint16_t> want = device;
    wrong += device[m.column] != m.device;
    if (way == "twice") want[m.column] = m.twice;
    for (uint64_t seed : {1ull, 2ull, 3ull}) {
      std::vector<uint16_t> out(kLat, 0xEEEE);
      emu::B.rng = seed;
      emu::shared_region(sum_s, sizeof sum_s);
      emu::run_grid(1, kThreads, 4u * (kLat + 8u), [&] { k_reduce(sums.data(), weight.data(), out.data(), 1e-5f, way == "once"); });
      for (uint32_t j = 0; j < kLat; j++)
        if (out[j] != want[j]) wrong++, printf("%s, seed %u, column %u: %04x, not %04x\n", name.c_str(), (unsigned)seed, j, out[j], want[j]);
    }
  }
  if (rows != 2) return fprintf(stderr, "no rows\n"), 2;
  printf("%s: %u rows of %u words, %u wrong\n", way.c_str(), rows, kLat, wrong);
  return wrong != 0;
}
