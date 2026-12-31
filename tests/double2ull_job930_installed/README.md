# Installed FP64 to unsigned int64 conversion replay

The standalone consumer replays the 193 inputs captured on GB10 in
job 930. The 3,088-byte golden stores two little-endian 64-bit words
per row, round-up first and nearest-even second. The frozen table
also carries the independent exact-rational expectations.

The test compares both intrinsic results to the raw capture and
checks both signs of zero and the largest binary64 input below 2^64.
Replacing upward rounding with nearest-even must change exactly
94 results, including halfway values and inputs adjacent to ties
and zero.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^double2ull_job930_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
