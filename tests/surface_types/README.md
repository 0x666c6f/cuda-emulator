# CUDA 13.5 surface signatures from an installed package

After building the install targets, run the replay with
`ctest --test-dir <build-directory> -R '^surface_types_installed$'`.

This compile-only fixture builds an independent CMake consumer linked to the
installed `cuda_emulator::cuda_emulator` target. It enables the emulator's vector
option and replays the recorded CUDA 13.5 signature matrix.

```sh
python3 -IB check.py --build-dir /path/to/cuda-emulator-build --config Release
python3 -IB check.py --prefix /path/to/installed/cuda_emulator --config Debug
```

The first invocation installs and relocates the package. The second copies an
existing installation into a temporary directory. The fixture uses GCC, CMake
and Python 3. It needs no GPU or CUDA toolkit for replay.

- `matrix.csv` records 735 combinations of surface geometry, call form and
  payload. The fixture compiles calls with and without a boundary argument and
  checks exact function pointer types, return types and exception specifications.
- `unsupported.csv` records 84 rejected calls, including value reads whose
  rejection requires instantiating the function body. The compiler diagnostics
  must identify each rejected call.
- The fault control modifies only a temporary installed copy of the layered
  cubemap write declaration, changing its final coordinate from `int` to
  `unsigned int`. All ordinary calls still compile. Exactly 35 function pointer
  checks must fail. Updating their expected coordinate type must restore all
  735 checks.

`results.json` records the CUDA 13.5 reference compiler, header digest and
supported probe digest. With CUDA 13.5 available, `python3 -IB audit.py
/usr/local/cuda-13.5` also audits the recorded matrix against NVIDIA's declarations.
