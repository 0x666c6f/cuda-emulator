# Indexed shuffle in the core

CPU check of `emu::shuffle_index` in `emu/cuda_emu.h`, in which every
lane names the lane it reads. It is synthetic and maps to no consumer test.

`__shfl_sync` is opt-in, because [head_zero_ties](../head_zero_ties) and other
callers define their own. Define `SPARKPLUG_EMU_SHFL_SYNC` before the first
include of an emulator header to get the core's.

```cpp
#define SPARKPLUG_EMU_SHFL_SYNC
#include "cuda_builtins.h"
```

One block of 64 threads (two warps) runs with three scheduler seeds. The two
warps have different source tables, with repeats and both end lanes.

| Check | Expected |
| --- | --- |
| `__shfl_sync` on `uint32_t` | 64 frozen words |
| `emu::shuffle_index` on `float` | 64 bit patterns: infinities, NaN payloads, signed zeros, subnormals |
| Thread 37 passes mask `0x0000ffff`, width 16 or source 32 | The process stops and names thread 37 |
| A 64-bit value | Does not compile |
| No opt-in, and a caller's own `__shfl_sync` | Compiles |
| A copy of the core in which lane 0's source serves the whole warp | 58 of 64 words wrong in each run |

The table and the frozen words come from the earlier check of the shim in
head_zero_ties. This check does not use that shim. The compiler's dependency
list must name only the `cuda_emu.h` under test, and the last row changes only
that header.

## Limits

- **Mask:** only `0xffffffff`, with all 32 lanes at the shuffle. CUDA also allows
  part of a warp.
- **Width:** only 32 lanes, so there are no subgroups of a warp.
- **Source:** 0 to 31. CUDA wraps a larger one. The emulator stops.
- **Value:** 32 bits.

It runs no consumer kernel or GPU, and says nothing about device parity, memory
order or timing.

With `BUILD_TESTING=ON`, CTest runs `indexed_core_values` for the first two
rows and `reject_mask`, `reject_width` and `reject_source` for the third.
Each rejection requires SIGABRT and the matching diagnostic.

The manual check also verifies the exact thread location, the remaining rows
and the header dependency. Run it from the repository root on Linux with
GNU C++17 and Python 3.

```sh
python3 tests/indexed_core/check.py
```
