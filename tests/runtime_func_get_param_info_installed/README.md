# Installed Runtime kernel parameter layout

The unchanged source from CUDA 13.5 GB10 gate 1363 queries four parameters on a live Runtime library kernel handle. The first out-of-range index must return 1, preserve both output sentinels, and leave all three output guards intact. The relocated consumer checks both default-stream modes and rejects a trace with two parameter layouts exchanged.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^runtime_func_get_param_info_installed$' -V`.
