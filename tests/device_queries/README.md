# GB10 device profile

Include `gb10_device.h` for the CUDA 13.5 property and attribute types and the
internal single-device profile. The two stateless queries live in
`emu::gb10`. Their return codes are the values observed for success (0),
invalid value (1) and invalid device (101). Null output takes precedence over
an invalid device, which in turn takes precedence over an invalid attribute.
An error leaves the output untouched. The profile does not select a device,
record last errors or provide public runtime entry points.

The values describe one GB10 and its driver at capture time. Support bits
describe the hardware, not what the emulator implements. The profile uses a
stable virtual UUID to avoid publishing the physical unit's identifier.
The test requires two queries to return the same nonzero UUID and clears
those 16 bytes before writing the record. Everything else in the 1,008-byte
property object is compared, including the 224 reserved bytes that the
driver leaves untouched. The test starts one buffer at 0x55 and one at zero.

## Reproduction

Compile the same probe with CUDA 13.5 for the reference and with the C++
compiler for CTest. Only the two query bindings differ. Run the reference on
a GB10 through the GPU queue. A different driver or memory configuration may
change the result. Inspect the field differences before updating any golden.

```sh
nvcc -std=c++17 -arch=sm_121a -x cu tests/device_queries/probe.cpp -o capture
gpuq run --class gate --owner device-queries --name gb10-profile -- sh -c './capture > captured.txt'
cmp tests/device_queries/gb10.txt captured.txt
cmake --build build --target gb10_device_queries
ctest --test-dir build -R '^gb10_device_queries$' --output-on-failure
```

The text record gives structure layout, field offsets, sizes and values,
normalized bytes, and the 144 enum values in probe order including the end
marker. Each `attr` row records ID, device, null-output flag, resulting value
(initially -1234567) and status. Device 0 accepts IDs 1 through 147 including
unnamed slots. The sweep covers 0 through 255, the full representable range
of this unscoped enum. Each `device` row records the ordinal and property
status with a valid and a null pointer. The final row checks a null pointer
on device 0.

Two independent hardware runs produced the same SHA-256 digest,
`66d1697d154b6446a218bd8bd4a1faf665df30ae55fbd94727924e90c509759e`.
The replay also requires rejection of a wrong warp size, error code and
grid-size offset.
