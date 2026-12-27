// SPDX-License-Identifier: Apache-2.0
#include "cuda_emu.h"
#include "api.h"

extern "C" SpkStatus k11_emu_index(SpkRt*, const SpkDsaIndexArgs*);

namespace {
// The same unqualified lookup used by the separately compiled kernel.
#ifdef SPARKPLUG_EMU_K11_FMAXF
static_assert(&fmaxf == &emu::k11::fmaxf);
#else
static_assert(&fmaxf == &::fmaxf);
#endif
static_assert(&fminf == &::fminf);

int pairs() {
  uint32_t ab[2];
  while (fread(ab, 1, sizeof ab, stdin) == sizeof ab) {
    const float r = fmaxf(emu::bits<float>(ab[0]), emu::bits<float>(ab[1]));
    if (fwrite(&r, sizeof r, 1, stdout) != 1) return 1;
  }
  return ferror(stdin) ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !strcmp(argv[1], "pairs")) return pairs();
  if (argc != 1) return 1;
  emu::require_build();
  SpkRt* rt = emu::runtime(20);
  SpkStepCtl ctl{};
  SpkSlotView slot{};
  slot.capacity_tokens = slot.kv_layers = 1;
  alignas(64) uint8_t kv[264];
  slot.kv_rows[0] = kv;
  alignas(64) uint16_t qkv[4 * 128];
  int32_t from[8]{}, sel[8 + SPK_DSA_EXTRA];
  SpkDsaIndexArgs a{};
  a.ops = SPK_DSA_EXTEND;
  a.ctl = &ctl;
  a.slot = &slot;
  a.rows = a.from_ctl = a.window = 1;
  a.q_heads = a.idx_heads = 2;
  a.head_dim = 128;
  a.idx_dim = 16;
  a.topk = 8;
  a.qkv = qkv;
  a.x = from;
  a.sel = sel;
  while (fread(qkv, 1, sizeof qkv, stdin) == sizeof qkv) {
    memset(kv, 0xa5, sizeof kv);
    memset(sel, 0xa5, sizeof sel);
    emu::B.rng = 1;
    if (k11_emu_index(rt, &a) != SPK_OK || rt->err[0]) return 2;
    if (fwrite(kv, sizeof kv, 1, stdout) != 1 || fwrite(sel, sizeof sel, 1, stdout) != 1) return 3;
  }
  return ferror(stdin) ? 1 : 0;
}
