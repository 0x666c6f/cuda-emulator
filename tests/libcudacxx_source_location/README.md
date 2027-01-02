# `cuda::std::source_location`, `__LINE__` and `__FILE__` in a kernel, with the answers of a GB10

`source_location.cu` takes, in a kernel: `source_location::current()` in the kernel, as a default argument of a function (which gives the place of the call), in a function of its own, a default-constructed `source_location`, and `__LINE__` and `__FILE__`. Each place gives its line, its column and hashes of `function_name` and of the file name without its folder.

- **Emulator:** the steps of docs/CCCL.md keep the line markers (`-E` without `-P`, #1398), and tests/libcudacxx_replay.py now does the same, from the folder of the source and by its name. So the lines and the file are those of the source, as `nvcc source_location.cu` has them (EMU-LCX-SOURCE-LOCATION-LINE-MARKERS-01).
- **GB10:** gate 2823, twice the same, every bit. **Python:** each line is that of its `// PLACE` mark, the column is 0 as libcu++ gives it with nvcc, the file is `source_location.cu`, the default-constructed place is line 0 with empty names, and the kernel's two places share a function name that the other function does not have.
- **Control:** `-DFAULT_LINE` puts `#line 900` before the kernel, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a source_location.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_source_location_replay` holds the answers to gb10.txt, `libcudacxx_source_location_faults` builds the program with each of -DFAULT_LINE and requires that each misses them,
and `libcudacxx_source_location_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
