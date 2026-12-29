# GB10 block occupancy

This standalone test covers the host queries
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` and
`cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`. The CPU model
is limited to the empty four-register kernel with no static shared memory.
It adds no public runtime entry points.

The 1,029 calls include both sides of each warp boundary, shared memory
allocation transitions, the default and opt-in dynamic limits, and valid
and invalid flags. The model rounds threads to whole warps and dynamic
memory to 128-byte units. It accounts for 1,024 reserved bytes per block,
102,400 bytes per multiprocessor, 48 warps and 24 resident blocks.

A nonpositive block size or unknown flag bits cause error 1 and leave the
output untouched. With supported flags, exceeding the thread or memory
limit succeeds with zero resident blocks. For example, after opting in,
a 32-thread block at 50,176 bytes fits twice, and at 50,177 bytes fits once.

## Trace and replay

Each line of `gb10.txt` contains the call kind, current dynamic limit,
thread count, requested bytes, flags, status, output, peek, get and
post-get peek. B denotes the basic query and F the variant with flags.
Prefix T selects the typed overload. The remaining calls pass a
`const void *` kernel address.

Build the CMake target `block_occupancy_probe` and run
`ctest -R '^block_occupancy_replay$' --output-on-failure`. The CPU executable
never reads the reference. The checker verifies two GB10 captures with
different initial output values. Only the 206 rejected calls preserve
those values. The test also lowers the CPU block limit by one thread and
requires exactly 33 positive counts at 1,024 threads to become zero.

For a new hardware capture, compile this same source with CUDA 13.5 from
the test directory. Compare standard output on GB10 for the default run
and a second run with `--alternate` against the digests in `check.py`.
The probe checks the kernel profile and verifies the opt-in setting.

    nvcc -std=c++17 -arch=sm_121a -x cu probe.cpp -o probe
