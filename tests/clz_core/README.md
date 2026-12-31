# `emu::clz` 32-bit leading-zero helper

`emu/cuda_builtins.h` defines `emu::clz(uint32_t v)`: a `constexpr`, `noexcept`,
pure integer 32-bit leading-zero helper for CUDA mask idioms such as the span of
the live rows in a mask (`const uint64_t vmax = vis0 + (31u - __clz(live));`).

## Interface and opt-in use

- **Default (`#include "cuda_builtins.h"`):** exposes `emu::clz(uint32_t v)` in
  `namespace emu` only. Zero (`0x00000000u`) returns `32u` using fixed-width
  unsigned shifts with no `__builtin_clz(0)` undefined behavior and no compiler
  width assumptions.
- **Why global `__clz` is not defined by default:** a caller may have its own
  `static inline uint32_t __clz(uint32_t v)`. Leaving global `__clz` and any `clz`
  macro absent by default prevents redefinition, overload ambiguity and macro
  collisions with it.
- **Opt-in global `__clz` for standalone device translation units:** define
  `CUDA_EMU_ENABLE_CLZ` before `#include "cuda_builtins.h"` to expose
  `static inline constexpr uint32_t __clz(uint32_t v) noexcept { return emu::clz(v); }`,
  or write a translation-unit-local wrapper forwarding to `emu::clz`.

## Standalone verification

Requires little-endian Linux, GNU C++17 and Python 3.8+. From the repository root:

```sh
timeout --kill-after=3s 90s nice -n 15 python3 -IB tests/clz_core/check.py
```

Add `--out DIR` to keep the build and the evidence files.

## What `check.py` verifies

1. **Core boundary (`tools/check_core.py`):** checks standalone core header
   includes, the list of the core's files, and a staged `cuda-emulator`
   package header/license layout.
2. **Coexistence and opt-in compile/runtime probes:**
   - `check.cpp` declares a global-scope symbol named `__clz` after default
     `#include "cuda_builtins.h"`, failing compilation if any default global
     `__clz` function, template, or macro leaked.
   - `coexist_probe.cpp` includes default `cuda_builtins.h` followed by a
     `__clz` of its own, proving zero collision under `-Wall -Wextra -Werror` and
     exact agreement between local `__clz(v)` and `emu::clz(v)`.
   - `optin_probe.cpp` defines `CUDA_EMU_ENABLE_CLZ` before
     `#include "cuda_builtins.h"` and runs the same `vmax` step.
3. **Scalar and fiber-launch exactness vs independent scalar oracles:**
   - `1,886` scalar masks (zero, all 32 single bits, high-bit patterns, all 256
     8-bit masks including all 16 masks of four rows, all 496 two-bit pairs,
     all 64 prefix/suffix masks, and 1,024 PRNG masks) checked through a
     non-constant-folded `volatile` boundary against independent MSB-scan and
     LSB-set-bit oracles.
   - `2` blocks × `64` threads (`128` lanes, `4` warps) launched via
     `emu::run_grid` across scheduler seeds `{1, 2, 3}` and `512`-byte pre/post
     guard fills `{0xC7, 0x38}`, testing lane-dependent masks, `__ballot_sync`
     warp masks (including an all-false `0u` warp ballot), shared-memory staging,
     and 64-bit `vis0 + (31u - emu::clz(live))` against independent C++ and
     Python byte-level oracles (`3,072` payload bytes).
4. **Predicted wrong-result controls (`exit 1` required):**

| Control | Defect | First wrong byte | Expected -> Observed | Wrong bytes |
| --- | --- | ---: | --- | ---: |
| `zero_returns_31` | Returns `31` instead of `32` when mask is `0` | `4` | `0x20 -> 0x1f` | `47` |
| `lowest_live_slot_on_multibit` | Uses lowest live bit instead of `31 - clz(live)` | `80` | `0x01 -> 0x00` | `132` |
| `vmax_off_by_one` | Computes `vis0 + (32 - clz(live))` | `40` | `0x00 -> 0x01` | `113` |

## Limits

- A check of a CPU helper. CTest runs it with the programs that CMake built.
- Nothing here shows GPU execution, SASS/PTX emission, memory ordering, or timing.
