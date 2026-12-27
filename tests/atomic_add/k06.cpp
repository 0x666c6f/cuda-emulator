// Use the existing checked __ldg path instead of L2 policy PTX.
#define SPK_L2HINT_K06 0
#define SPARKPLUG_EMU_ATOMIC_ADD_U32
#include <cuda_emu.h>

namespace {
alignas(128) thread_local uint32_t smem[32768];
}

#define spk_launch_alone emu::launch
#include "k06_batch.cu"
#undef spk_launch_alone

namespace {
bool check(SpkRt* rt, bool active) {
  constexpr uint32_t rows = 5, mid = 4096, lat = 768;
  constexpr uint32_t bytes = 2 * (mid * lat / 4 + mid * lat / 64 * 2);
  // One expert with zero scales. Route only token 3, or leave both queues empty.
  static uint32_t record[bytes / 4] = {}, input[rows * lat / 2] = {};
  constexpr uint32_t limit = 2, slots = 32 + rows;
  uint32_t groups[1 + 2 * limit + 3 * slots] = {};
  groups[0] = active;
  groups[1 + limit] = active;
  groups[1 + 2 * limit] = 3;
  groups[1 + 2 * limit + 2 * slots] = 0x3f800000u;
  std::vector<uint16_t> h(rows * mid + 4, 0x5555u);
  std::vector<uint32_t> y(rows * lat + 4, 0x55555555u);
  SpkExpertArgs a = {};
  a.experts.format = SPK_FMT_W25Q2;
  a.experts.dev = record;
  a.experts.n = mid;
  a.experts.k = lat;
  a.experts.bytes = a.experts.stride_bytes = bytes;
  a.a = input;
  a.groups = groups;
  a.h = h.data() + 2;
  a.y = y.data() + 2;
  a.rows = rows;
  a.top_k = 1;
  a.flags = 1;  // no reduce or norm
  emu::weights(record, bytes);
  if (!spk_expert_batch_takes(&a) || spk_expert_batch(rt, &a) != SPK_OK) return false;
  // W2 resets W1. One SM means one final out-of-work ticket after 768 / 128 items.
  const auto* queues = static_cast<uint32_t*>(rt->expert_next);
  constexpr uint32_t stride = SPK_EXPERT_NEXT_BYTES / 4;
  for (uint32_t i = 0; i < 4 * stride; ++i) {
    const uint32_t expected = i == stride ? (active ? 7u : 1u) : 0u;
    if (queues[i] != expected) {
      fprintf(stderr, "K06: queue word %u expected %u got %u\n", i, expected, queues[i]);
      return false;
    }
  }
  for (size_t i = 0; i < h.size(); ++i) {
    const bool written = active && i >= 2 + 3 * mid && i < 2 + 4 * mid;
    if (h[i] != (written ? 0u : 0x5555u)) {
      fprintf(stderr, "K06: wrong W1 word at %zu: %04x\n", i, unsigned(h[i]));
      return false;
    }
  }
  for (size_t i = 0; i < y.size(); ++i) {
    const bool written = active && i >= 2 + 3 * lat && i < 2 + 4 * lat;
    const bool marker = i >= 2 && i < 2 + rows * lat && (i - 2) % lat == 0;
    if (y[i] != (written ? 0u : marker ? 0x7fc5a17eu : 0x55555555u)) return false;
  }
  return true;
}
}  // namespace

int main() {
  emu::shared_region(smem, sizeof smem);
  SpkRt* rt = emu::runtime(1);
  for (uint64_t seed : {1ull, 2ull, 3ull}) {
    emu::B.rng = seed;
    if (!check(rt, false) || !check(rt, true)) return 1;
  }
  puts("K06: W1 + W2, empty and one active group, queues, scratch and guards, 3 seeds");
}
