# Installed stream priority for explicit default handles

CUDA 13.5 produced `gb10.txt` on GB10 in both default-stream modes
(gate 1162). The installed consumer runs that same source in both modes.
It compares the status, priority, and guards for `cudaStreamLegacy` and
`cudaStreamPerThread`. It also compares null-output status and the
callback refusal with a writable guarded output. A planted output write
is rejected for each handle independently.

With `CUDA_EMULATOR_FIXTURES=ON`, run
`ctest --test-dir BUILD_DIR -R '^stream_priority_special_handles_installed$' -V`.
