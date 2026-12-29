# cuda/warp: shuffles, matches and lane masks

The fixture exercises `cuda::device::warp_shuffle_idx`, `_up`, `_down` and `_xor`, `warp_match_any`, `warp_match_all` and `lane_mask` with CUDA 13.5 libcu++. Its local header overlay connects the upstream device wrappers to the emulator's existing indexed shuffle, masked reduction and match primitives. The installed consumer stages the overlay with its own sources and obtains the emulator headers and library from a clean `find_package(cuda_emulator)` prefix.

`golden.txt` records the answer count and SHA-256 for each of the 49 cases from GB10 job 286. The replay compares 11,804,672 64-bit answers on each of four lane schedules.

| Cases | What |
|---|---|
| `every_*` | the instruction with every offset, clamp value and segment mask, in each mode |
| `high_*` | offsets with bits above the fifth, and an index for each lane |
| `up_*`, `down_*`, `xor_*`, `idx_*` | the libcu++ functions with widths of 1 to 32, for types of 1 to 20 bytes, in all ways to write the call. Two thirds of the groups are some lanes of a warp, and most often two groups do different shuffles at the same time |
| `any_*`, `all_*` | matches of `bool` and of 1 to 20 bytes, in two groups that ask different questions |
| `lane_mask` | the masks of a lane, and the operators |

| Test | What |
|---|---|
| `libcudacxx_warp_orders`, `_mixed` | the answers, in two orders of the lanes each |
| `libcudacxx_warp_cases`, `_races_cases` | calls that have to stop, groups that have to meet, and that none of this orders memory |
| `libcudacxx_warp_fault_0` to `_5` | an emulator with one fault, such as a lane that reads the wrong lane: just the cases that use it differ |
| `libcudacxx_warp_refused` | what does not compile. nvcc refuses the same but for the first limit below |
| `libcudacxx_warp_installed` | clean installed consumer with no source-tree references in compiler and linker inputs; repeats the 49-case replay, 94 runtime checks and 10 compile probes, and catches wrong sparse and full-warp sources and a wrong lane mask |

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl
cmake --build build --target libcudacxx_warp libcudacxx_warp_races cuda_emulator_device_error_text
ctest --test-dir build -R '^libcudacxx_warp' --output-on-failure --no-tests=error
```

The CPU probes set `CCCL_DISABLE_FP16_SUPPORT` to skip CCCL’s extended half-type probes and `CUDA_EMU_ENABLE_VECTORS` so its type traits see the CUDA vector types. The overlay uses only the installed simulator primitives. CUDA device capture uses the toolkit headers directly.

## Limits

- `lane_mask::all_active()` does not compile, with a message. The emulator tells by the place in the source which lanes are together, and all callers of that function have one place. Use `lane_mask{__activemask()}`.
- A shuffle that reads a lane outside its mask stops. PTX gives it no answer. So does one whose lanes disagree on the mode, the width or, but for `idx`, the offset.
- A lane of the mask that has ended stops the launch. By PTX, a GPU goes on without it.
- A shuffle over some lanes takes one exchange for each lane that is read, so its time says nothing about a GPU.

## The answers of a GPU

The CUDA capture splits compilation into eight parts.

```sh
nvcc=/usr/local/cuda-13.5/bin/nvcc
for k in 0 1 2 3 4 5 6 7; do
  "$nvcc" -std=c++17 -w -O3 -arch=sm_121a -DPART=$k -c tests/libcudacxx_warp/device.cu -o part$k.o
done
"$nvcc" -arch=sm_121a part?.o -o warp_gpu
gpuq run --class gate --owner emu-device-lib --name warp-gb10 --max-minutes 20 -- sh -c './warp_gpu > warp_gpu.out'
python3 -IB tests/libcudacxx_warp/check.py --freeze warp_gpu.out > tests/libcudacxx_warp/golden.txt
```
