# Installed FP64 square-root boundary replay

The standalone consumer replays the 527 inputs captured on GB10 in
job 886. The 8,432-byte golden stores two little-endian binary64
words per row, nearest-even first and round-down second. The frozen
table also carries the independent exact-rational expectations.
Inputs include both signed zeros, subnormals, and neighbors of exact
squares and squared midpoints of adjacent roots.

The test compares both intrinsic results to the raw capture. Its
rounding control substitutes round-down for nearest-even and must
change exactly 280 results. A separate control clears the sign of a
zero result and must change only the negative-zero anchor.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^dsqrt_job886_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
