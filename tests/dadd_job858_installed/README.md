# Installed FP64 addition boundary replay

The standalone consumer replays the 562 operand pairs captured on GB10
in job 858. The 8,992-byte golden stores two little-endian binary64
words per row, nearest-even first and round-down second. The frozen
table also carries both independent exact-rational expectations.
The cases cover normal midpoints and neighbors, cancellation, and
subnormal boundaries.

The test compares both intrinsic results to the raw capture. Its
rounding control substitutes round-down for nearest-even and must
change exactly 208 results. This includes 28 exact cancellations whose
zero sign changes and 180 cases in the normal midpoint group.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^dadd_job858_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
