# Synthetic `columns::a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too` fixture

Manual standalone CPU fixture modeled after
`columns::a_pass_with_y_off_a_16_byte_boundary_has_its_bits_too` in Sparkplug's
`crates/sparkplug-cuda/tests/columns.rs` (`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`).
It uses only this repository (`emu/api.h`, `emu/cuda_builtins.h`, `emu/cuda_fp16.h`,
`emu/api.cpp`, `emu/cuda_emu.cpp`, and `tests/frozen_byte_compare.py`) and leaves
all core, adapter, CMake, and consumer files unchanged.

This fixture runs scaled test-local `[256, 32]` MXFP4 kernels (`12` experts,
`top_k = 10`, `8` scale groups in W2, `2` tiles of `16` outputs per expert with
near, uncrowded-far, and crowded tiles) on the CPU functional emulator. It does
not execute Sparkplug's production `.cu` files, `CudaBackend`, or a GPU, and
claims `0/190` production parity coverage.

## Build and run

To verify the independent pure-Python IEEE-754 oracle and frozen SHA-256 pins
without compiling or running C++:

```sh
python3 -IB tests/columns_y_off16/check.py --check-oracle
```

The oracle adds up an `mma` as a GB10 does (`../mma_gb10/README.md`), in its own integers. With the exact sum rounded once,
as before, 1 to 1,331 words of each `routed_h` and `y` and 4 of one `out` were others; the predicted faults are the same.

On little-endian Linux with GNU C++17 and Python 3.8+, compile into an isolated
temporary directory and run the checker:

```sh
out=$(mktemp -d) &&
nice -n 15 g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off \
  -Iemu -Iemu/include \
  emu/api.cpp emu/cuda_emu.cpp tests/columns_y_off16/launch.cpp \
  -o "$out/y_off16" &&
nice -n 15 python3 -IB tests/columns_y_off16/check.py "$out/y_off16"
```

## What is checked

For both `rows = 24` (`<= 32` step regime, `O_LINE` 8-chain sum tree) and
`rows = 700` (`> 600` pass regime, `O_TILE` 4-range sum tree):

1. **Load-time W2 column reordering (`many_far`):** Reorders `12` experts through
   a `0x5A`-prefilled scratch image that is immediately overwritten with `0xA5`
   before any MoE launch, producing `142` far rows and `12/24` crowded tiles
   (`aux = 2`), with `5/24` uncrowded far-list tiles and `7/24` pure 2-bit-delta
   tiles matching the Python definition byte-for-byte (`324a1339...`).
2. **Pass 1 (`y` at `+8` off a 16-byte boundary, `Zeros::Most`):** Allocates
   `y` at `base + 128 + 8` (`uintptr_t(y) % 16 == 8`), preserving `8`-byte front
   and back alignment sentinels plus `128`-byte outer guards. At `rows = 24`,
   queued `O_LINE` sparse-pack W2 runs and leaves `queue = (0, 378)`. At
   `rows = 700`, `y % 16 != 0` rejects the `float4` blocked GEMM and dispatches
   unqueued `O_TILE` sparse-pack W2 (`queue = false`, skipping `columns_gemm`
   despite `rows > 600`) while resetting `queue[0] = 0` so `queue = (0, 0)`.
3. **Pass 2 (`after`, `y` 16-byte aligned, `Zeros::Half`, same runtime queues):**
   Immediately runs on the persistent `expert_next` queues left by Pass 1. At
   `rows = 700`, 16-byte aligned `y` dispatches queued `cp.async` + `float4`
   `columns_gemm`. Across dual memory fills (`0xEE` and `0x11`), `plain` and
   `columns` match each other and frozen SHA-256 oracle digests via
   `tests/frozen_byte_compare.py` on `routed_h`, `y`, `out`, full `h`, guards,
   and launch traces. All `mmap` input buffers are sealed `PROT_READ`.
4. **Refusal and predicted-byte mutations:**
   - `misaligned4`: `y` at `+4` (`y % 8 == 4`) returns status `2` with `0` grid
     launches and all output/guard bytes untouched.
   - `drop-last-col` (`rows = 24`): omitting column `255` from active packs
     fails in `p1_y` at byte `2688` (`want 0x52`, `got 0x48`).
   - `mask-y-align16` (`rows = 24`): masking `y` to `& ~15` corrupts byte `0`
     of the 8-byte front alignment guard `[y - 8 .. y)` (`got 0x9a`).
   - `wrong-order-700` (`rows = 700`): using `O_LINE` instead of `O_TILE` on the
     `y`-off-16B fallback fails in `p1_y` at byte `3596` (`want 0xa1`, `got 0xa0`).
   - `dirty-queue-700` (`rows = 700`): omitting `*other = 0` on Pass 1 leaves
     `queue[0] = 1` so Pass 2 skips W1 item `0`, failing in `p2_h` at byte `1024`
     (`want 0x00`, `got` prefill `0xee` / `0x11`).
