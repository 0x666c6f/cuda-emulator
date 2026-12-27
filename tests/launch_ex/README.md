# Launch through a configuration

CPU check of `cudaLaunchKernelEx` in [emu/launch_ex.h](../../emu/launch_ex.h). It is synthetic and maps to no consumer
test.

| Check | Expected |
| --- | --- |
| Geometry | 1,536 threads of a 3 x 2 x 4 grid run once each and see their own grid, block and index |
| Shared memory | Launches of 0, 16 and 4,096 bytes have exactly that size, with the guard behind it intact |
| Arguments | A 176-byte struct, a pointer, a null pointer, narrowing and a user conversion arrive converted, once for the launch |
| Private copies | Threads that write to their parameters change neither another thread's nor the caller's |
| Order | Six launches on two streams, each of which reads all that the one before wrote |
| Attributes | None with a bad pointer, one, and two: the kernel runs once each time |
| 18 refusals | SIGABRT, the exact message, and the kernel has not run |
| Six calls | One compiles. A wrong number of arguments, a reference, a destructor and a wrong type do not |
| 18 copies of the header with one fault each | The check above that is meant to find it does |

The first six run with three scheduler seeds. CTest runs them as `launch_ex_values` and each refusal as `reject_*`. The
manual check adds the rest. Run it from the repository root on Linux with GNU C++17 and Python 3.

```sh
python3 tests/launch_ex/check.py
python3 tests/launch_ex/check.py SPARKPLUG_GIT_REPOSITORY
```

The second form also compiles the unchanged `spk_launch_alone` and `spk_launch_as` of Sparkplug's `common.cuh`, from the
blobs that `adapters/sparkplug/source.sha256` pins. It runs them with and without a recorder in front of
`cudaLaunchKernelEx`:

| Launch | Stream | Attributes |
| --- | --- | --- |
| Alone, main lane | main | none, also with `pdl` on |
| Alone, side lane | side | priority, or none if the runtime has none |
| Dependent, main lane | main | programmatic serialization, or none with `pdl` off |
| Dependent, side lane | side | programmatic serialization and priority |

## For a kernel's wrapper

```cpp
#include "cuda_emu.h"   // adapters/sparkplug
#include "launch_ex.h"
// the kernel's own mappings, then its unchanged .cu
```

Do not define `spk_launch_alone`: the consumer's own runs. `spk_launch` stays the adapter's `emu::launch`, which reads
neither lane nor attributes. A launch needs a region from `emu::shared_region` of its shared memory plus 4,096 bytes, also
when it uses none.

## Limits

- **Time:** launches never overlap. A launch alone and a dependent one give the same bytes, and a missing wait or stream
  dependency is not found.
- **Kernel attributes:** `__launch_bounds__`, `cudaFuncSetAttribute` and the size limit on parameters are not checked.
- **Grid x:** the fault without its limit is not among the copies, because 2^31 blocks take too long to run.

It runs no consumer kernel or GPU.
