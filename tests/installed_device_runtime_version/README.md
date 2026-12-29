# Installed CUDA runtime-version replay

The eight-selector cudaLimit census is complete. cudaRuntimeGetVersion
was selected as the next installed acceptance case because job 626
found a reproducible host/device difference and the existing job 626
reference runs standalone.

The relocated consumer calls the installed public host
cudaRuntimeGetVersion. A fixture-local CPU reference models the
measured device response. CUDA 13.5.79 on GB10 returned status 0 on
both surfaces but different raw values: 6000 from device code and
13050 from host code. Both values replaced the starting integers
-1 and -2. Debug and Release check the complete records for all
three repetitions in both default-stream modes.

The fault controls substitute the host value into device output and
leave the device output unchanged. Both must fail the device value
comparison while preserving statuses and host records. This fixture
covers valid pointers and the measured CUDA build.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^installed_device_runtime_version$' --no-tests=error --output-on-failure
