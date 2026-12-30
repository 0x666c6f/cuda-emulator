# Installed FP64 multiplication replay

The standalone consumer replays the 310 inputs captured on GB10 in job
845. The 4,960-byte capture stores two little-endian binary64 words per
row, nearest-even first and toward zero second. The frozen table carries
both words computed by the exact-rational oracle. The corpus includes
normal midpoints and their neighbors, subnormal boundaries, and both
signed-zero anchors retained from job 409.

The main check compares both intrinsic results to the raw capture.
The fault control substitutes toward-zero multiplication for nearest-even
and must change exactly 128 results. Of these, 48 are in the normal
midpoint group and 80 are in the subnormal-boundary group.

From the repository root, configure the optional fixture, build the
package libraries, and run the test.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^dmul_job845_installed$' --output-on-failure

The test installs and relocates both the package and the consumer.
