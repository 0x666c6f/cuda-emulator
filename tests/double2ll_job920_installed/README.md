# Installed FP64 to signed int64 conversion replay

The standalone consumer replays the 301 inputs captured on GB10 in
job 920. The 4,816-byte golden stores two little-endian 64-bit words
per row, nearest-even first and toward zero second. Outputs are raw
two's-complement signed-int64 encodings; the frozen table also carries
the independent exact-rational expectations.

The test compares both intrinsic results to the raw capture and
requires both input endpoints: -2^63 and the largest binary64 value
below +2^63. Replacing nearest-even with toward-zero conversion must
change exactly 124 results, including 44 halfway ties and 80 adjacent
inputs.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^double2ll_job920_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
