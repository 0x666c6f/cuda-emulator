# CUB and Thrust

The headers of CUB and Thrust from a CUDA toolkit run as they are: `cub::DeviceReduce::Sum` launches CUB's own kernels, with their own tuning for an `sm_121a`, and those run on the emulator. Opt-in, outside API 1.
All of it is held to [captures of a GB10](../tests/cccl/README.md), sums of `float` and `double` too.

```sh
flags="-std=c++17 -DCUDA_EMU_ENABLE_TEXTURES -DCUDA_EMU_ENABLE_HALF_CLASSES -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -pthread -Iemu -Iemu/include"
g++ $flags -include nvcc.h -include cccl.h -isystem /usr/local/cuda-13.5/include/cccl -x c++ -E -P -DCUDA_EMULATOR_TRANSLATE_PTX program.cu -o in.ii
python3 tools/inline_ptx.py in.ii -o out.ii
g++ $flags -w -O2 -c out.ii -o program.o
g++ -pthread program.o $(python3 tools/shared_memory.py program.o) -lcuda_emulator_sim -ldl -o program
```

`cccl.h` comes behind `nvcc.h` and before everything of CCCL. The [translation](INLINE_PTX.md) is needed because CUB has PTX of its own, and a statement that
it does not know stops when a kernel comes to it. Launches of your own with `<<<…>>>` are written [as elsewhere](CUDA_SCOPE.md).

## How it works

`cccl.h` lets CCCL see a compiler of one pass, such as nvc++: host and device code are one, and `if target` asks at run time whether a kernel runs. Two files of CCCL have a stand-in in `emu/include`: `<nv/target>` for that question,
and Thrust's `triple_chevron_launch.h`, through which both libraries launch. Without `cccl.h` both hand on to CCCL's own.

CUB sizes its launches by the device. It gets the answers of a GB10: 48 processors, and blocks per processor from the warps and the shared memory of a block. Registers would count too, and only nvcc knows them. A sum of floating-point
numbers depends on these answers, and all that were tried came out with the bits of a GB10.

## What runs

| | Held to a GB10 |
|---|---|
| `cub::DeviceReduce` | `Sum`, `Min`, `Max`, `ArgMax`, `ReduceByKey` |
| `cub::DeviceSegmentedReduce` | `Sum`, `Reduce` |
| `cub::DeviceScan`, `DeviceSegmentedScan` | `InclusiveSum`, `ExclusiveScan`, `ExclusiveSumByKey`, `InclusiveSegmentedSum` |
| `cub::DeviceRadixSort`, `DeviceMergeSort`, `DeviceSegmentedSort`, `DeviceSegmentedRadixSort` | Keys and pairs, up and down, of 8, 32 and 64 bits, `float` and `double` |
| `cub::DeviceSelect`, `DevicePartition`, `DeviceRunLengthEncode` | `If`, `Flagged`, `FlaggedIf`, `Unique`, `UniqueByKey`, `Encode`, `NonTrivialRuns` |
| `cub::DeviceMerge`, `DeviceTopK`, `DeviceFind`, `DeviceMemcpy` | `MergeKeys`, `MergePairs`, `MaxKeys`, `MinKeys`, `FindIf`, `LowerBound`, `Batched` |
| `cub::DeviceHistogram`, `DeviceAdjacentDifference`, `DeviceTransform`, `DeviceFor` | `HistogramEven`, `HistogramRange`, `SubtractLeftCopy`, `Transform`, `Bulk` |
| libcu++ | `cuda::barrier` in a `__shared__` variable, `cuda::memcpy_async`, the functions of `<cuda/warp>`, sums and products of `complex<float>` |
| Thrust | `sort`, `stable_sort`, `sort_by_key`, `reduce`, `transform_reduce`, `count_if`, scans, `copy_if`, `stable_partition`, `unique`, `set_union`, `set_difference`, `lower_bound`, `gather`, `tabulate`, `minmax_element` |

Other algorithms may run. They have no evidence yet. Of the 373 public headers of CUB, Thrust and libcu++ in CUDA 13.5 all compile but seven: `<cuda/launch>` and six that name more device attributes, `<cuda/devices>` first.

## What to know

- **Order of the blocks:** scans and all that is made of them wait for earlier blocks. They need `CUDA_EMU_BLOCK_ORDER` as it is by default, and stop with another one.
- **No elements:** some algorithms launch for them too, such as `cub::DeviceFind`. A GB10 answers `cudaErrorInvalidValue`, and so does this.
- **Scans of floating-point numbers** come out with other last bits from run to run on a GB10, from 100,000 elements on. Here they are always the same.
- **A product and a sum in one expression** are rounded twice here, and once with nvcc's default. Write `fmaf` where it matters.
- **Types:** CCCL is told that there are no `__half`, `__nv_bfloat16`, FP8, FP6, FP4 and `__float128`.
- **Mathematical functions in your functors** have the host's bits, unless your source includes `device_math.h` [behind all headers of CCCL](../tests/cccl/algorithms.cu): then they have those of a GB10. CCCL refuses that header in front of its own.
- **`lane_mask::all_active()`** has one `__activemask()` for all its callers, so lanes that call it on both sides of an `if` count as one group, where a GB10 has two. Write `lane_mask{__activemask()}` there.
- **In a kernel** CUB and Thrust do not launch, as with nvcc without `-rdc=true`.
- **Loads that promise constant memory** (`ld.global.nc`) take any memory here. Without `cccl.h` they need `emu::weights`.
