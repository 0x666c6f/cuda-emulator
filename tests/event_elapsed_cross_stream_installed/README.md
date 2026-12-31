# Installed elapsed-time replay across explicit streams

The installed consumer records a timing-enabled start on one nonblocking stream and synchronizes it before recording a timing-enabled stop on another nonblocking stream. The second stream is synchronized separately. Both event records and stream synchronizations must return success. The elapsed-time call must return 0, write a finite nonnegative duration and preserve both adjacent output guards.

CUDA 13.5 GB10 gate 1269 verified the row in legacy and per-thread default-stream modes. The relocated consumer compares both modes to that row and rejects injected status, guard and timing faults.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_elapsed_cross_stream_installed$' -V`.
