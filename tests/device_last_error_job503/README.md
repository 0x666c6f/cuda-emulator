# GB10 job 503 device last-error CPU reference

This standalone test checks a clean device error slot before and after
successful child launches. It is registered under CUDA_EMULATOR_FIXTURES
and has no emulator library dependency.

Spark A job 503 captured three identical runs per default-stream mode
using CUDA 13.5.79 on sm_121a. The replay compares 30 ordered device
peek and get calls in each mode. The default child writes 42 once.
The fire-and-forget child writes 73 once. The idle guard remains -99
with no child execution. Device and host records are stored and compared
separately. A synthetic shared-slot control exposes a pending host error
to device reads and fails.

The fixture models successful child completion before the host copy.
Nonzero device-slot behavior and stream scheduling are outside the
measured reference.

    cmake -S . -B build -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target device_last_error_job503_probe
    ctest --test-dir build -R '^device_last_error_job503$' --output-on-failure

For GB10 reproduction, compile gb10.cu with nvcc for sm_121a using
-rdc=true and either --default-stream legacy or --default-stream per-thread.
In a gpuq allocation, pass a path for the host trace and redirect stdout
to the device trace. Compare both outputs with the matching TSVs in fixtures/.
