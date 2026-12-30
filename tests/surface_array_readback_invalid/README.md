# Invalid and zero-extent pitched array readback

This installed-consumer CTest replays 20 pitched array-to-host `cudaMemcpy3D` cases.
It covers one successful 2D copy, 16 rejected calls and three successful zero-extent
no-ops. It compares all 55,850 destination bytes, including row and plane padding
and both guards. The fault control flips one byte after the leading guard in each
rejected case. The checker requires exactly that difference in all 16 cases.

GB10 job 372 supplied the status, changed-byte count and destination size for each
case. Job 567 repeated that CUDA 13.5 workload with a full byte dump and reproduced
all 20 rows verbatim. The compressed capture stores the host buffers concatenated
in manifest order. The CUDA probe writes the array origin before attempting the
readback. The installed consumer performs the equivalent surface write on a host
staging buffer and uploads it to the array before testing public `cudaMemcpy3D`.

To reproduce the GB10 snapshot on Spark A, compile from this test directory and run
the probe through the nonexclusive GPU queue:

```sh
nvcc -O2 -std=c++17 -arch=sm_121a capture.cu -o capture
gpuq run --class gate --owner "<queue owner>" --max-minutes 3 -- ./capture /absolute/path/host.bin
```

To replay through CTest, run `ctest -R '^surface_array_readback_invalid_installed$'`
from the configured build directory after building the install targets. The test
installs the package into a fresh directory, moves it and builds a separate CMake
consumer. To replay against an existing install, run
`python3 -IB check.py --prefix /path/to/installed/cuda_emulator --config Debug`
(or use `Release`).
