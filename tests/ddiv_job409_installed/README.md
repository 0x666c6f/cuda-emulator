# Installed FP64 division replay

This standalone CPU consumer compares all 8,192 raw binary64 outputs from
GB10 job 409 records 816–819. The four modes are round down, nearest-even,
up and toward zero. It checks every bit, including both signs of zero and
NaN words. The covered input set has 2,048 operand pairs per mode.

Build the emulator package with CMake, Make and a C++17 compiler first, then run the installed test.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_FIXTURES=ON
cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
ctest --test-dir build -R '^ddiv_job409_installed$' --output-on-failure
```

The script installs and moves the emulator
package before building the consumer, checks the compiler dependency on the
relocated header, then installs and moves the consumer before running it.

The control substitutes round-toward-zero for nearest-even. Expect 894
differences in the nearest-even column and zero in the other three.

## Frozen inputs and outputs

`inputs.bin` contains 2,048 pairs of little-endian 64-bit input words.
`expected.bin` contains four consecutive arrays of 2,048 little-endian 64-bit
result words in the mode order above. The raw comparison uses the original
GPU results. It applies no NaN or signed-zero normalization.

To regenerate the two files, pass the retained `gb10-409-source.bin` and the
repository's `tests/gb10_replay/source` directory to `extract.py`. The extractor
checks the full capture digest, the regenerated input hash, and each
selected output column against the source replay's recorded digest.

```sh
python3 -IB extract.py /path/to/gb10-409-source.bin \
  /path/to/cuda-emulator/tests/gb10_replay/source .
```
