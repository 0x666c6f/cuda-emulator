# GB10 surface replay

The same `access.cu` kernels run on the emulator and on a GB10. CUDA uses an array allocated with
`cudaArraySurfaceLoadStore`. The CPU launcher binds a packed buffer and runs lane zero of a whole warp.
Each read and write has a separate launch. No sample relies on a read observing a write from the same launch.

From the repository root, with the CPU library configured and the CUDA 13.5 compiler on the capture machine:

```sh
cmake --build build --target surface_replay
ctest --test-dir build -R '^surface_gb10$' --output-on-failure
nvcc -std=c++17 -arch=sm_121a -x cu tests/surface/run.cpp -o build/capture
gpuq run --owner emu-surface --class gate --name surface-replay -- python3 -IB "$PWD/tests/surface/check.py" "$PWD/build/capture" --device
```

The device command deliberately causes 34 illegal-address errors, one read and one write on each applicable axis
in a fresh process. Only error 700 at synchronization is accepted. CTest requires the emulator to abort with the
surface boundary diagnostic for those same inputs. Nine CPU checks also exercise the default mode, binding lifetime,
capacity, geometry, access width, alignment, mode validation and null destinations.

## Records

The inputs are the `shapes` table, type order, coordinate loops and integer bit generator in `run.cpp`. They
include both zeros, subnormals, infinities and signed NaNs with payloads. The generator initializes every cell
before measurement. A sample consists of three little-endian 32-bit coordinates, the write operand, both read
forms before and after the write, then the full packed array copied back independently of the surface reads.
There are 8,595 samples over 15 types, 2,955,870 bytes total. The executable takes the shape number from 0 to 6
and emits the corresponding binary stream on stdout.

`golden.txt` holds SHA-256 digests of the GB10 streams split by `check.py`. Each read digest covers the input
fields and four results per sample. Each write digest covers the input fields and every byte of the array after
each write. A one-bit fault in each result stream must fail the same comparison. The integer probes distinguish
signed z in 3D from layer and face indices: 65536 selects index 0, 65537 selects 1, and -1 clamps to the last
layer or face. See `surface_gb10` for the CPU replay, which needs no toolkit.
