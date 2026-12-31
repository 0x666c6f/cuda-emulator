# GB10 launch error replay

This test isolates host validation for one empty kernel on the default stream.
Its code stays in the test directory. It does not expose CUDA entry points,
translate launch syntax, execute a grid on the CPU or modify the emulator's
existing rejection rules.

The same probe supplies the inputs to both builds. With CUDA 13.5 it issues
real launches on a GB10. The CPU build uses the emulator's dimension and
configuration types and a private validator. The syntax case reads the last
error immediately after submission. The basic case uses the direct return
value. The extended case unpacks the launch configuration and rejects streams
and attributes outside the fixture. Accepted CPU submissions count one empty
grid each. A separate state test supplies an artificial completion failure
to distinguish completion from immediate rejection.

## Reference

The original capture and a second run with this probe have the same SHA-256
digest, `48a4e2b191933d6cca2d78e19b10a7d096ba3d6bf833d3470223b36cad78dab2`.
The CPU executable reads no reference data. Each line in `launch.txt` lists
the case, path, immediate result, peek, consuming read, peek after consumption
and synchronization result. The checker compares all bytes.

- Each path has 8 accepted configurations and 16 rejected with
  `cudaErrorInvalidValue` (1). All immediate errors clear on the consuming read.
- The empty kernel accepts 49,152 dynamic shared bytes by default and 101,376
  after opt-in. The two extra rows record the successful limit change and the
  failed request for 101,377 bytes.
- The negative control grants one extra byte before opt-in. The comparison
  must reject exactly the three `smem-over` rows, one for each path.

## Run

Run the CPU checks from the repository root with tests enabled in the build.

```sh
cmake --build build --target launch_error_probe launch_error_state
ctest --test-dir build -R '^launch_error_' --output-on-failure
```

Compare a fresh hardware run without replacing the stored capture.

```sh
nvcc -std=c++17 -arch=sm_121a -x cu tests/launch_errors/probe.cpp -o launch-capture
gpuq run --class gate --owner launch-errors --name verify-launch -- sh -c './launch-capture > fresh.txt'
cmp tests/launch_errors/launch.txt fresh.txt
```
