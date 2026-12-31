# Lane-private local memory with signed byte displacement

This fixture adds register-plus-literal addresses for the 156 plain and
volatile scalar, vector and b128 local load/store spellings. Each is tested
with 32-bit and 64-bit local address registers, using both a positive decimal
and a negative hexadecimal byte displacement. The base is deliberately
misaligned. The emulator computes the effective address at register width
and checks its natural alignment and the running lane's stack bounds.
Register-only local operations belong to the separate #692 change.

The two identical CUDA 13.5.79 `sm_121a` runs in Spark A gate 1271 wrote
479,232 bytes in 624 distinct per-form slots with eight lanes each. Each
96-byte load record contains raw destination registers. Each store record
contains the entire local tile, including the two guards. See the [form map](per_form_map.json)
and [PTX addressing reference](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands).

An independent byte oracle checks register extension and store guards.
CPU replay exercises three block-order policies, six ptxas/translator
refusals, two translator range refusals, three runtime traps and two wrong
addresses. The traps use a misaligned address, a global object and a different
lane's still-live stack. Volatile cases verify addressing and bytes in
lane-private storage.

To recapture through a nonexclusive gate on Spark A, generate the fixture
with `python3 -B forms.py <temporary-directory>/forms.inc`, then build
`run.cu` with `/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2`
and add the generated include directory with `-I`. Run the executable twice
with different output paths and compare both outputs to `gb10_golden.bin`.
Replay with `ctest --test-dir <build> -R '^inline_ptx_local_displacement$' --output-on-failure`.
