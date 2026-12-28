#include <array>
#include <cstdio>
#include <iterator>

#include "api.h"

namespace {
// Derive the expected words from the consumer's types, independently of the library's table.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
constexpr uint32_t expected[] = {
    CUDA_EMULATOR_API, CUDA_EMULATOR_ABI,
    sizeof(emu::Lane), sizeof(emu::Copy), sizeof(emu::Fiber), sizeof(emu::Block), sizeof(std::function<void()>),
    offsetof(emu::Fiber, state), offsetof(emu::Fiber, tid), offsetof(emu::Fiber, lane),
    offsetof(emu::Fiber, copies), offsetof(emu::Fiber, group), offsetof(emu::Fiber, barrier),
    offsetof(emu::Fiber, barrier_round), offsetof(emu::Fiber, barrier_has_round),
    offsetof(emu::Block, cur), offsetof(emu::Block, grid), offsetof(emu::Block, dims), offsetof(emu::Block, idx),
    offsetof(emu::Block, rng), offsetof(emu::Block, sm), offsetof(emu::Block, sm_size)};
#pragma GCC diagnostic pop

constexpr uint32_t have = std::size(expected);
static_assert(std::size(emu::kLayout) == have, "review the expected word list before running");
struct Case {
  uint32_t n, copied;
};
constexpr Case cases[] = {{0, 0}, {1, 1}, {have - 1, have - 1}, {have, have}, {have + 1, have}, {UINT32_MAX, have}};

// One leading guard, room for the entire layout and two trailing guards, even for n == 0.
using Buffer = std::array<uint32_t, 1 + have + 2>;
enum class Result { ok, total, leading, prefix, suffix };

Result check(const Buffer& buf, uint32_t total, uint32_t copied, uint32_t fill) {
  if (total != have) return Result::total;
  if (buf.front() != fill) return Result::leading;
  for (uint32_t i = 0; i < copied; ++i)
    if (buf[1 + i] != expected[i]) return Result::prefix;
  for (size_t i = 1 + copied; i < buf.size(); ++i)
    if (buf[i] != fill) return Result::suffix;
  return Result::ok;
}

bool run(Case c, uint32_t fill) {
  Buffer buf;
  buf.fill(fill);
  const uint32_t total = cuda_emulator_layout(buf.data() + 1, c.n);
  const Result result = check(buf, total, c.copied, fill);
  if (result != Result::ok) {
    constexpr const char* reason[] = {"ok", "total", "leading guard", "prefix", "suffix"};
    std::fprintf(stderr, "wrong %s (returned %u, expected total %u)\n", reason[static_cast<int>(result)], total, have);
    return false;
  }

  // Each isolated fault must fail for its own reason. Never use n as a scratch index.
  if (c.copied < have && check(buf, c.copied, c.copied, fill) != Result::total) return false;
  if (c.copied > 0) {
    Buffer wrong = buf;
    wrong[c.copied] ^= 1u;  // last copied word
    if (check(wrong, total, c.copied, fill) != Result::prefix) return false;
  }
  Buffer excess = buf;
  excess[1 + c.copied] ^= 1u;
  return check(excess, total, c.copied, fill) == Result::suffix;
}
}  // namespace

int main() {
  for (uint32_t fill : {0xa5a5a5a5u, 0x5a5a5a5au}) {
    for (Case c : cases) {
      if (!run(c, fill)) {
        std::fprintf(stderr, "layout check or control failed at n=%u fill=%08x\n", c.n, fill);
        return 1;
      }
    }
  }
  std::printf("layout prefix PASS: %u words, %zu limits, two fills, fault controls rejected\n", have, std::size(cases));
}
