// One complete warp per input record. All operand and result words cross the pipe unchanged.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include "api.h"
#include "cuda_builtins.h"
#include "mxf4_emu.h"

thread_local int p1::emu_rounding = 0;

namespace {
using Word = uint32_t;
struct Lane {
  Word a[4], b[2], sa, sb, c[4];
};
struct Packet {
  Word selector;
  Lane lanes[32];
};
static_assert(sizeof(Packet) == 1540 && sizeof(float) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
alignas(128) Word guard[1024];

using Op = void (*)(float*, const Word*, const Word*, Word, Word);

template <size_t... I>
Op select_op(Word selector, bool grouped, std::index_sequence<I...>) {
  // Increasing (byte A, thread A, byte B, thread B), with the last varying fastest.
  static constexpr Op ops[] = {
      &p1::mma_mxf4_fragments<2 * (I / 16), I / 8 % 2, 2 * (I / 4 % 2), I % 4>...};
  static constexpr Op grid[] = {
      &emu::mma_mxf4_grouped<2 * (I / 16), I / 8 % 2, 2 * (I / 4 % 2), I % 4>...};
  return grouped ? grid[selector] : ops[selector];
}

bool apply(const Packet& x, bool grouped) {
  if (x.selector >= 32) return false;
  const Op op = select_op(x.selector, grouped, std::make_index_sequence<32>{});
  Word out[32][4];
  std::memset(out, 0xa5, sizeof out);
  emu::run_grid(1, 32, 0, [&] {
    const unsigned lane = threadIdx.x;
    const auto& in = x.lanes[lane];
    float d[4];
    std::memcpy(d, in.c, sizeof d);
    op(d, in.a, in.b, in.sa, in.sb);
    std::memcpy(out[lane], d, sizeof d);
  });
  return std::fwrite(out, 1, sizeof out, stdout) == sizeof out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  // Pass the out-of-range values through. Only the instruction may reject them.
  const bool grouped = !std::strcmp(argv[1], "grouped");
  if (grouped) p1::emu_rounding = 2;  // This invalid legacy mode must have no effect on the separate call.
  else if (!std::strcmp(argv[1], "-1")) p1::emu_rounding = -1;
  else if (!std::strcmp(argv[1], "0")) p1::emu_rounding = 0;
  else if (!std::strcmp(argv[1], "1")) p1::emu_rounding = 1;
  else if (!std::strcmp(argv[1], "2")) p1::emu_rounding = 2;
  else return 2;
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  Packet packet;
  uint64_t count = 0;
  while (const size_t n = std::fread(&packet, 1, sizeof packet, stdin)) {
    if (n != sizeof packet || !apply(packet, grouped)) return 3;
    ++count;
  }
  return count && emu::launch_count() == count && !std::ferror(stdin) && !std::fflush(stdout) ? 0 : 4;
}
