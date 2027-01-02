# Installed Runtime kernel names

This consumer uses the same source that CUDA 13.5 ran on GB10 in gate 1340. It loads a Runtime PTX library, queries two distinct live library kernel handles, and checks both exact names and adjacent output guards. The relocated consumer replays both default-stream modes and rejects a trace with the names exchanged.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^runtime_func_get_name_installed$' -V`.
