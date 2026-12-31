# Launch through a configuration

CPU check of `cudaLaunchKernelEx` in [emu/launch_ex.h](../../emu/launch_ex.h). It is synthetic.

| Check | Expected |
| --- | --- |
| Geometry | 1,536 threads of a 3 x 2 x 4 grid run once each and see their own grid, block and index |
| Shared memory | Launches of 0, 16 and 4,096 bytes have exactly that size, with the guard behind it intact |
| Arguments | A 176-byte struct, a pointer, a null pointer, narrowing and a user conversion arrive converted, once for the launch |
| Private copies | Threads that write to their parameters change neither another thread's nor the caller's |
| Order | Six launches on two streams, each of which reads all that the one before wrote |
| Attributes | None with a bad pointer, one, and two: the kernel runs once each time |
| 26 refusals | SIGABRT, the exact message, and the kernel has not run. The seven sizes over the limits come alone, and with a block that is not whole warps |
| Six calls | One compiles. A wrong number of arguments, a reference, a destructor and a wrong type do not |
| 20 copies of the header with one fault each | The check above that is meant to find it does |

The first six run with three scheduler seeds. CTest runs them as `launch_ex_values` and each refusal as `reject_*`. The
manual check adds the rest. Run it from the repository root on Linux with GNU C++17 and Python 3.

```sh
python3 tests/launch_ex/check.py
```

## For a kernel's launcher

```cpp
#include "cuda_emu.h"
#include "launch_ex.h"
// the launcher that fills in a cudaLaunchConfig_t, unchanged
```

A launch needs a region from `emu::shared_region` of its shared memory plus 4,096 bytes, also when it uses none.

## Limits

- **Time:** launches never overlap. A launch alone and a dependent one give the same bytes, and a missing wait or stream
  dependency is not found.
- **Kernel attributes:** `__launch_bounds__`, `cudaFuncSetAttribute` and the size limit on parameters are not checked.
- **Sizes:** `emu::run_grid` has the same limits with the same words, see [its test](../launch_limits/README.md). A copy without one of them is
  found by the second fault of the launch, which `emu::run_grid` tells first. So no copy starts a large grid.

It runs on no GPU.
