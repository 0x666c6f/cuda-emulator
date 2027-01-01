# Installed elapsed-time replay with completed events in reverse order

The consumer records, separates and synchronizes two timing-enabled events on an explicit nonblocking stream. The forward and reversed elapsed-time calls must both return success and leave the adjacent output guards intact. The forward duration must be finite and positive, and the reverse duration must be finite, negative and bitwise equal to the negated forward duration.

The retained Runtime CUDA GB10 golden file confirms both success statuses and bitwise negation. Strict sign and guard checks for this sequence have local CPU evidence. The relocated consumer checks both default-stream modes and injects independent faults into the comparison.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^event_elapsed_reversed_completed_installed$' -V`.
