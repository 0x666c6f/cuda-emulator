# Installed stream priority clamps

The same public C++17 consumer built with CUDA 13.5 for sm_121a produced
`gb10.txt` on GB10 in both default-stream modes (nonexclusive gate 1151).
The capture records the range and its two endpoints and the clamped readback
for requests `-999` and `999`. The installed replay compares every row and
checks that the stream API calls succeed. Substituting unclamped positive
readback `999` must fail the exact comparison in each mode.

With `CUDA_EMULATOR_FIXTURES=ON`, run
`ctest --test-dir BUILD_DIR -R '^stream_priority_clamp_installed$' -V`.
For an existing relocated install, run
`bash installed.sh --relocated RELOCATED_PREFIX NEW_RESULTS_DIR`.
