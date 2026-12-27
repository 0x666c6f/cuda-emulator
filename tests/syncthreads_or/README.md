# Block predicate OR

Define `SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR` before including `cuda_builtins.h`.
The [CUDA synchronization contract](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#synchronization-functions)
requires a block barrier and a nonzero result exactly when at least one predicate is nonzero.
The emulator returns 0 or 1. Its existing full-warp, one-dimensional block rules apply.

Each macro expansion has separate state on the host thread running the grid.
Each fiber contributes once before yielding at that site. The last arrival saves the
result and clears the accumulator. The scheduler checks participation and site identity
before it resumes anyone. Even a fast fiber that reaches the next iteration cannot
overwrite the saved result before the other fibers read it. Blocks run sequentially.
The scheduler cannot distinguish divergent iterations of the same source site.

From the repository root with GNU C++ on Linux:

```sh
python3 -IB tests/syncthreads_or/verify.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target syncthreads_or --parallel 1
ctest --test-dir build -R '^(reject_)?syncthreads_or_' --output-on-failure --no-tests=error
```

The two-block launches check every thread, all pre-barrier shared writes and
single evaluation across seven consecutive votes. The rounds are none, all,
first, middle, last, none, last. Four nonzero scheduler seeds vary execution
between fixed runs. A smaller intervening launch checks reuse with fewer fibers.
Host use, a scheduler callback, a missing thread, split vote sites and a mixed
plain barrier must abort. The Python check probes disabled, local and enabled
spellings and compiles a private mutant counting only warp zero. The first
mismatch must occur at block 0, round 3, thread 0, when only thread 64 votes true.
These are CPU functional checks only. They do not measure device memory ordering.
