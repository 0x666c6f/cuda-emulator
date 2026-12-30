# Installed FP64 reciprocal rounding replay

The standalone consumer replays the 195 inputs captured on GB10 in
job 905. The 3,120-byte golden stores two little-endian binary64
words per row, round-up first and round-down second. The frozen table
also carries the independent exact-rational expectations. Inputs cover
powers of two and neighboring encodings, the transition to subnormal
reciprocals, overflow boundaries, and five anchors retained from job
409. The anchors include both signs of infinity and zero.

The test compares both intrinsic results to the raw capture.
Substituting round-down for round-up must change exactly 168 results.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^drcp_job905_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
