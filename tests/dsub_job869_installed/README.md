# Installed FP64 subtraction boundary replay

The standalone consumer replays the 516 operand pairs captured on GB10
in job 869. The 8,256-byte golden stores two little-endian binary64
words per row, nearest-even first and round-down second. The frozen
table also carries the independent exact-rational expectations.
The cases cover power-of-two and normal midpoints, cancellation, and
both sides of the normal-to-subnormal boundary.

The test compares both intrinsic results to the raw capture. Its
rounding control substitutes round-down for nearest-even and must
change exactly 204 results. These include 36 exact cancellations whose
zero sign changes and 168 cases in the midpoint groups.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^dsub_job869_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
