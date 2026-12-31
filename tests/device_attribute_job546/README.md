# GB10 device attribute reference, job 546

Job 546 used CUDA 13.5.79 on GB10 to run the public device
cudaDeviceGetAttribute call for ordinal 0 with valid output pointers.
The source is gb10.cu. Build it with nvcc -arch=sm_121a -rdc=true -O2
and --default-stream legacy or --default-stream per-thread. The
executable writes device records to stdout and host records to the
output path supplied as its sole argument.

| Attribute | CUDA ID | Status | Value |
|---|---:|---:|---:|
| Maximum threads per block | 1 | 0 | 1024 |
| Warp size | 10 | 0 | 32 |
| Compute capability major | 75 | 0 | 12 |
| Compute capability minor | 76 | 0 | 1 |

All three runs in each mode produced identical records. CTest compares
each CPU reference status and value independently and checks the raw
TSV bytes for both modes. Host records have their own captures. A
fault swaps the two device values for maximum threads per block and
warp size. The test requires exactly those two mismatches and verifies
that device statuses and the host trace still match.

The CPU reference is a test executable. Public runtime behavior is
outside this fixture. Other attributes, invalid ordinals and invalid
output pointers are unmeasured.

## Run the CPU reference

    cmake -S . -B build -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target device_attribute_job546_probe
    ctest --test-dir build -R '^device_attribute_job546$' --output-on-failure --no-tests=error
