# `__brkpt`, `__prof_trigger` and `__pm0` to `__pm3`

The names behind the switch `CUDA_EMU_DEBUG_NAMES`. `gb10.txt` is what a GB10 did (driver 580.196.07, no debugger or profiler). CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) gave the
same lines. Each has the case, the result of `cudaDeviceSynchronize`, and how many of 64 threads left a mark before and after the call.

| Call | GB10 | Emulator |
|---|---|---|
| `__prof_trigger(0)` to `(15)` | the kernel goes on | the same |
| `__prof_trigger` of any other number | the launch succeeds, `cudaDeviceSynchronize` gives `cudaErrorLaunchFailure` (719), and so does each later call on the context | the process stops and names the thread |
| `__brkpt()` | the same, as at `__trap()` | the same |
| `__pm0()` to `__pm3()` | read hardware counters | does not compile, with the reason |

The emulator gives no status 719: it stops, as it does for `__trap`. How many threads of other warps go on before the kernel ends depends on time, so for a kernel that ends the marks are not compared.

```sh
ctest --test-dir build -R '^debug_names$' --output-on-failure --no-tests=error
```

CTest replays the 32 cases. It also checks that no name is there without the switch, that a program's own functions of these names then compile, and that a counter is refused in a dead branch and
in a template that nobody uses. A header with the names on by default, and one with a made-up counter, have to fail.

With a CUDA toolkit and a GB10, `device.cu` makes the lines anew. Each case is a process with a context of its own and a limit of 15 seconds:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a tests/debug_names/device.cu -o gpu && ./gpu
```
