# GB10 job 526 device ordinal and count CPU reference

This standalone test models one initialized, visible device with ordinal
0 selected. It checks the statuses and outputs of cudaGetDevice and
cudaGetDeviceCount independently. The host trace is stored and compared
separately. The swapped-output control exchanges the device ordinal and
count while preserving both status fields and the entire host trace.

Spark A job 526 ran three captures per default-stream mode on CUDA
13.5.79 targeting sm_121a. Both modes return status 0 and ordinal 0, and
status 0 and count 1. The raw controls and device records are in fixtures/.
Invalid pointers, uninitialized runtime, multiple or zero visible
devices, and nonzero selected ordinals are outside this reference.

    cmake -S . -B build -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target device_ordinal_job526_probe
    ctest --test-dir build -R '^device_ordinal_job526$' --output-on-failure

For hardware reproduction, compile gb10.cu with CUDA 13.5 for sm_121a
using -rdc=true and either --default-stream legacy or --default-stream
per-thread. Run in a GB10 gpuq allocation, pass a host trace filename,
and redirect standard output to a separate device trace.
