/* dsa_window.cpp — narrow standalone CPU emulator fixture for window vs. independent single-row
 * score scratch layout, 26000-word stride, 0x7FC01234 untouched tail, and 512-byte buffer guards.
 *
 *   dsa_window INPUTS OUTPUT FILL
 *
 * Built and run by dsa_window.py against emu/api.cpp and emu/cuda_emu.cpp alone (API 1 public
 * surface only; no Sparkplug adapter, no K11 E4M3/BF16 math claim, no selector, no K12, no GPU). */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "api.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"

namespace {

constexpr uint32_t kCapacity = 26000u;
constexpr uint32_t kScoresStride = 26000u;
constexpr uint32_t kTopK = 2048u;
constexpr uint32_t kUnset = 0x7FC01234u;

constexpr uint32_t kQueryRows = 4u;
constexpr uint32_t kStepRows = 4u;
constexpr uint32_t kStepPos = 4u;
constexpr uint32_t kTileSpan = 256u;
constexpr uint32_t kGridBlocks = 24u;
constexpr uint32_t kBlockThreads = 256u;

constexpr uint32_t kIdxHeads = 4u;
constexpr uint32_t kIdxDim = 4u;
constexpr uint32_t kKeyWords = 5u;

constexpr size_t kBufGuard = 512u;
constexpr uint8_t kRoGuardByte = 0xA5u;

static_assert(kStepRows * kTileSpan / kStepPos / 32u == kBlockThreads / 32u,
              "two warps per window row across the two halves of a 256-position span");

alignas(128) thread_local float shared_words[4096];

struct StepCtl {
  uint64_t position;
};

struct WindowArgs {
  const float* keys;
  const float* q_idx;
  const float* head_w;
  const StepCtl* ctl;
  float* scores;
  uint64_t capacity;
  uint32_t scores_stride;
  uint32_t scores_rows;
  uint32_t rows;
  uint32_t topk;
};

constexpr size_t window_smem_bytes(uint32_t rows) {
  return static_cast<size_t>(kTileSpan * kKeyWords + rows * kIdxHeads * (kIdxDim + 1u)) * sizeof(float);
}

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "dsa_window: %s\n", what.c_str());
  std::exit(3);
}

template <class T>
struct GuardedBuf {
  uint8_t* raw = nullptr;
  size_t count = 0;
  uint8_t guard = 0;

  GuardedBuf(size_t n, uint8_t fill_val) : count(n), guard(fill_val) {
    const size_t payload = n * sizeof(T);
    const size_t total = (2u * kBufGuard + payload + 127u) & ~size_t(127u);
    void* p = nullptr;
    if (posix_memalign(&p, 128u, total) != 0 || !p) fail("allocation failed");
    raw = static_cast<uint8_t*>(p);
    std::memset(raw, fill_val, total);
  }
  GuardedBuf(const GuardedBuf&) = delete;
  GuardedBuf& operator=(const GuardedBuf&) = delete;
  ~GuardedBuf() { std::free(raw); }

  T* data() { return reinterpret_cast<T*>(raw + kBufGuard); }
  const T* data() const { return reinterpret_cast<const T*>(raw + kBufGuard); }
  size_t payload_bytes() const { return count * sizeof(T); }
  size_t frame_bytes() const { return 2u * kBufGuard + payload_bytes(); }

  void verify_guards(const char* label) const {
    const uint8_t* post = raw + kBufGuard + payload_bytes();
    for (size_t i = 0u; i < kBufGuard; ++i) {
      if (raw[i] != guard) fail(std::string(label) + ": pre-guard clobbered");
      if (post[i] != guard) fail(std::string(label) + ": post-guard clobbered");
    }
  }
};

void reset_scores_scratch(float* scores_ptr, size_t total_words) {
  for (size_t i = 0u; i < total_words; ++i) {
    std::memcpy(scores_ptr + i, &kUnset, sizeof(uint32_t));
  }
}

/* Up to four rows of a window share one staged 256-key span in shared memory: warps 2k and 2k+1
 * score row k across the two 128-position halves of the span, writing only s < position + k + 1. */
__global__ void k_window_scan(const WindowArgs& a) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (a.rows == 0u || a.rows > kStepRows || a.rows > a.scores_rows) return;

  float* key_sm = shared_words;
  float* q_sm = key_sm + kTileSpan * kKeyWords;
  float* hw_sm = q_sm + a.rows * kIdxHeads * kIdxDim;

  const uint64_t base_pos = a.ctl->position;
  const uint64_t chunks = (base_pos + a.rows + kTileSpan - 1u) / kTileSpan;
  const uint64_t row_stride = a.scores_stride;
  bool q_staged = false;

  for (uint64_t item = blockIdx.x; item < chunks; item += gridDim.x) {
    const uint64_t c0 = item * kTileSpan;
    const uint64_t vis0 = base_pos + 1u;
    uint32_t live = 0u;
    uint32_t highest_k = 0u;
    for (uint32_t k = 0u; k < kStepRows; ++k) {
      const uint64_t visible = vis0 + k;
      if (k < a.rows && visible > a.topk && visible <= a.scores_stride && visible <= a.capacity && c0 < visible) {
        live |= 1u << k;
        highest_k = k;
      }
    }
    if (live == 0u) continue;

    const uint64_t vmax = vis0 + highest_k;
    if (!q_staged) {
      const uint32_t q_total = a.rows * kIdxHeads * kIdxDim;
      for (uint32_t i = tid; i < q_total; i += kBlockThreads) q_sm[i] = a.q_idx[i];
      const uint32_t hw_total = a.rows * kIdxHeads;
      if (tid < hw_total) hw_sm[tid] = a.head_w[tid];
      q_staged = true;
    }

    const uint32_t n = (vmax - c0 < kTileSpan) ? static_cast<uint32_t>(vmax - c0) : kTileSpan;
    const uint32_t key_floats = n * kKeyWords;
    const float* key_src = a.keys + c0 * kKeyWords;
    for (uint32_t i = tid; i < key_floats; i += kBlockThreads) {
      key_sm[i] = __ldg(key_src + i);
    }
    __syncthreads();

    const uint32_t k = warp >> 1;
    const uint32_t s0 = (warp & 1u) * (32u * kStepPos) + lane;
    const float* qk = q_sm + k * kIdxHeads * kIdxDim;
    const float* hwk = hw_sm + k * kIdxHeads;
    float* row_out = a.scores + static_cast<uint64_t>(k) * row_stride + c0;

    if (((live >> k) & 1u) && s0 < n) {
      for (uint32_t j = 0u; j < kStepPos; ++j) {
        const uint32_t s = s0 + 32u * j;
        if (s < n && c0 + s < vis0 + k) {
          const float* kp = key_sm + static_cast<size_t>(s) * kKeyWords;
          const float scale = kp[4];
          float score = 0.0f;
          for (uint32_t h = 0u; h < kIdxHeads; ++h) {
            const float* qh = qk + h * kIdxDim;
            float dot = __fmul_rn(qh[0], kp[0]);
            dot = __fmaf_rn(qh[1], kp[1], dot);
            dot = __fmaf_rn(qh[2], kp[2], dot);
            dot = __fmaf_rn(qh[3], kp[3], dot);
            const float relu = max(__fmul_rn(dot, scale), 0.0f);
            score = __fadd_rn(score, __fmul_rn(hwk[h], relu));
          }
          row_out[s] = score;
        }
      }
    }
    __syncthreads();
  }
}

struct CaseSpec {
  uint32_t first;
  uint32_t rows;
  uint64_t position;
};

constexpr CaseSpec kLaunches[] = {
    {0u, 2u, 3000ull},
    {0u, 1u, 3000ull},
    {1u, 1u, 3001ull},
    {0u, 3u, 25990ull},
    {0u, 1u, 25990ull},
    {1u, 1u, 25991ull},
    {2u, 1u, 25992ull},
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) fail("usage: dsa_window INPUTS OUTPUT FILL");
  char* end = nullptr;
  const unsigned long fill_ul = std::strtoul(argv[3], &end, 0);
  if (end == argv[3] || *end != '\0' || fill_ul > 255ul) fail("invalid fill byte");
  const uint8_t fill_byte = static_cast<uint8_t>(fill_ul);

  emu::require_build();
  emu::shared_region(shared_words, sizeof shared_words);

  constexpr size_t kKeysFloats = static_cast<size_t>(kCapacity) * kKeyWords;
  constexpr size_t kQFloats = static_cast<size_t>(kQueryRows) * kIdxHeads * kIdxDim;
  constexpr size_t kHwFloats = static_cast<size_t>(kQueryRows) * kIdxHeads;
  constexpr size_t kExpectedBytes = (kKeysFloats + kQFloats + kHwFloats) * sizeof(float);

  std::ifstream in_file(argv[1], std::ios::binary);
  if (!in_file) fail("cannot open inputs");
  const std::vector<uint8_t> in_bytes((std::istreambuf_iterator<char>(in_file)), std::istreambuf_iterator<char>());
  if (in_bytes.size() != kExpectedBytes) fail("unexpected input byte length");

  GuardedBuf<float> keys_buf(kKeysFloats, kRoGuardByte);
  GuardedBuf<float> q_buf(kQFloats, kRoGuardByte);
  GuardedBuf<float> hw_buf(kHwFloats, kRoGuardByte);
  GuardedBuf<StepCtl> ctl_buf(1u, kRoGuardByte);

  const size_t keys_bytes = kKeysFloats * sizeof(float);
  const size_t q_bytes = kQFloats * sizeof(float);
  const size_t hw_bytes = kHwFloats * sizeof(float);
  std::memcpy(keys_buf.data(), in_bytes.data(), keys_bytes);
  std::memcpy(q_buf.data(), in_bytes.data() + keys_bytes, q_bytes);
  std::memcpy(hw_buf.data(), in_bytes.data() + keys_bytes + q_bytes, hw_bytes);

  emu::weights(keys_buf.data(), keys_bytes);

  std::ofstream out_file(argv[2], std::ios::binary | std::ios::trunc);
  if (!out_file) fail("cannot open output");

  for (const CaseSpec& spec : kLaunches) {
    if (spec.first + spec.rows > kQueryRows) fail("launch exceeds query rows");
    ctl_buf.data()->position = spec.position;

    GuardedBuf<float> scores_buf(static_cast<size_t>(spec.rows) * kScoresStride, fill_byte);
    reset_scores_scratch(scores_buf.data(), static_cast<size_t>(spec.rows) * kScoresStride);

    const WindowArgs args = {
        keys_buf.data(),
        q_buf.data() + static_cast<size_t>(spec.first) * kIdxHeads * kIdxDim,
        hw_buf.data() + static_cast<size_t>(spec.first) * kIdxHeads,
        ctl_buf.data(),
        scores_buf.data(),
        kCapacity,
        kScoresStride,
        spec.rows,
        spec.rows,
        kTopK,
    };

    emu::run_grid(kGridBlocks, kBlockThreads, window_smem_bytes(spec.rows), [&] { k_window_scan(args); });

    keys_buf.verify_guards("keys");
    q_buf.verify_guards("q_idx");
    hw_buf.verify_guards("head_w");
    ctl_buf.verify_guards("ctl");
    if (std::memcmp(keys_buf.data(), in_bytes.data(), keys_bytes) != 0) fail("keys modified");
    if (std::memcmp(q_buf.data(), in_bytes.data() + keys_bytes, q_bytes) != 0) fail("q_idx modified");
    if (std::memcmp(hw_buf.data(), in_bytes.data() + keys_bytes + q_bytes, hw_bytes) != 0) fail("head_w modified");
    if (ctl_buf.data()->position != spec.position) fail("ctl modified");

    out_file.write(reinterpret_cast<const char*>(scores_buf.raw), static_cast<std::streamsize>(scores_buf.frame_bytes()));
    if (!out_file) fail("failed writing output frame");
  }

  out_file.flush();
  if (!out_file) fail("failed flushing output");
  return 0;
}
