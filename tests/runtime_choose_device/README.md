# cudaChooseDevice

`cudaChooseDevice(int* device, const cudaDeviceProp* prop)` returns the device whose properties best
match `*prop`. [probe.cpp](probe.cpp), one source for nvcc and the emulator, records the return code,
the device written and the current device afterwards for: a zeroed description (first runtime call),
null `prop`, null `device`, both null, `major.minor` of 12.1, 12.0, 99.9, 1.0 and -1.-1, a description no
device has (name, all global memory, 2^30 SMs), every byte 0xff, and a call from a host callback.

On a GB10 (CUDA 13.5.79, driver 580.196.07, nonexclusive gpuq gate job 2264, two identical runs,
SHA-256 `e68811d6760ee8e12a876c434e5226cc29930f3fa4585b27e030ed488cbe47b6`) every non-null
description chooses device 0 with `cudaSuccess`; a null pointer gives `cudaErrorInvalidValue` and
leaves the output alone; the current device stays 0; and inside a host callback the call succeeds.
[gb10.txt](gb10.txt) is that output.

`check.py` first holds `gb10.txt` to independent rules, and requires two wrong rules to differ from it:
a failed call that writes its output, and a refusal inside a host callback. It then builds the probe
against a relocated install with `-include nvcc.h -include device_names.h` and compares stdout byte for
byte. `cudaDeviceProp` itself comes from the device-properties headers (`device_names.h`, `gb10_device.h`),
which today reach a program only that way or through `cccl.h`, not through `cuda_runtime.h`.

Capture: `nvcc -O2 -std=c++17 -gencode arch=compute_121a,code=sm_121a probe.cpp -o probe && ./probe`.
