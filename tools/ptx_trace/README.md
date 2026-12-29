# Observe one PTX grid

This is an experimental reader for previously assembled, trusted PTX. It runs one
selected entry on the emulator, records the dynamic instructions of each lane,
groups them into warp issues and estimates a GB10 runtime. Use it to ask **what
changed between two kernels**. Check any timing conclusion on the device.
Neither a counter nor a prediction is evidence of CUDA functional coverage.

This tool does not instrument the simulator library or change the installed
interface. By default the optional source markers expand to `((void)0)`
and do not evaluate their arguments. The reader is separate from the
[inline assembly pass](../../docs/INLINE_PTX.md). A program outside this
reader's subset may still work with that pass.

## CPU replay

From the repository root, using GNU C++17 and Python 3, build and run the
three tests. No CUDA installation, downloads or administrator privileges
are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 2 --target ptx_trace_transfer ptx_trace_sweep \
    ptx_trace_plain ptx_trace_flow ptx_trace_probe
ctest --test-dir build -R '^inline_ptx_trace_' --output-on-failure
t=tools/ptx_trace
build/ptx_trace_transfer build/example >build/raw.bin
python3 -IB "$t/gb10.py" build/example-0.json
python3 -IB "$t/project.py" project build/example-0.json build/example-0.sites \
    "$t/tests/transfer.map.json" > build/attributed.json
python3 -IB "$t/gb10.py" build/attributed.json
```

`transfer` runs four inputs. Each profile is one invocation. `sweep` runs
65,536 lanes. [The driver](tests/driver.cpp) writes binary input/output pairs,
including guards, to standard output. [The checks](tests/replay.py) require
the SHA-256 digests of the GB10 runs, perturb actual output bits and check
the counter predictions independently. The 313,344 and 34,603,520 bytes
include the echoed inputs. The arithmetic coverage includes all 65,536 short
bit patterns and selected signed zeros, infinities, subnormals and NaNs.
These cases collectively exercise all 95 actions. They do not exhaust the
32-bit or 64-bit domains. [The marker example](tests/flow.cu) also compares
7,392 bytes with GB10 while running with and without counters.

## Collect another entry

1. Use the same compiler, flags and input generator as the CUDA program under
   test. Save PTX, its assembled binary, register and shared memory usage and
   the actual launch dimensions. Select a single symbol, including any
   mangling. `decode.py` takes PTX 9.x, `sm_121a` and 64-bit addressing.
   It generates only a table of numeric operands and known actions.
2. Follow [driver.cpp](tests/driver.cpp). Compile the host harness against
   `cuda_emulator::sim` with `CUDA_EMULATOR_PTX_TRACE=1`. Include
   `replay.h` and the generated table. One table per translation unit.
   Register each global allocation with `Buffers::add`. Use disjoint named
   regions, at least 32-byte aligned, at most 4 GiB each. Mark writable ones
   explicitly. Pack `Arguments` in parameter order, matching the device ABI.
3. Call `emu::ptx_trace::run` with the output stream, kernel name, arguments,
   buffers, grid size, block size, registers per thread, static and dynamic
   shared bytes per block, launch type and an optional site stream. Supply
   the actual device register count, **not** the number of PTX registers.
   The launch types are `stream`, `dependent`, `graph` and `graph_dependent`.
4. Verify the input and output buffers against the real CUDA launch before
   using a profile. Preserve enough detail to distinguish left-over bytes
   in untouched lanes from outputs. The counters never determine success.
5. Give `gb10.py` one grid JSON file or a JSON array in serial execution
   order. `--repeated` permits initial cache residency when the named
   allocations of the entire graph fit in L2. `--max-only` removes the
   empirical partial-overlap term. The result gives predicted microseconds
   for each launch and the graph, resource ceilings and the largest limiter.

The following example regenerates the reader input, the optional compiler
mapping and the transfer capture. CUDA 13.5 was used for the checked-in
examples. Build the sweep similarly with `-DSWEEP` and `sweep.ptx`.
Always compare the native instructions in the annotated and original
binaries first. The mapping assumes identical machine code. A mismatched
or unrecognized source map invalidates that projection.

```sh
t=tools/ptx_trace
python3 -IB "$t/decode.py" "$t/tests/transfer.ptx" --entry transfer -o build/transfer.inc
ptxas -arch=sm_121a -O3 -v "$t/tests/transfer.ptx" -o build/transfer.cubin
ptxas -arch=sm_121a -O3 -lineinfo "$t/tests/transfer.ptx" -o build/lines.cubin
cuobjdump -sass build/transfer.cubin >build/plain.sass
cuobjdump -sass build/lines.cubin >build/lines.sass
cmp build/plain.sass build/lines.sass
nvdisasm -gp build/lines.cubin >build/lines.txt
python3 -IB "$t/project.py" prepare "$t/tests/transfer.ptx" transfer build/lines.txt >build/map.json
g++ -std=c++17 -O3 -DDEVICE -I"$CUDA_HOME/include" "$t/tests/driver.cpp" -lcuda -o build/device
```

Run the following command only inside an authorized GB10 correctness job.

```sh
build/device build/transfer.cubin >build/hardware.bin
cmp build/raw.bin build/hardware.bin
```

## What the counters mean

* A lane records executed instruction sites, branch outcomes and addresses
  in program order. A warp issue groups the lanes ready at the lowest next
  instruction site. This approximates structured SIMT reconvergence.
  Count one issue, plus the active population in the lane total. A split
  is a conditional branch with both outcomes in that issue.
* Count requested bytes and the union of bytes separately for each issue.
  Record global 32-byte sectors, 128-byte lines and sectors beyond a compact
  packing of the same distinct bytes. A repeated address can be a broadcast.
  None of these counts is a DRAM transaction counter. Reuse histograms are
  a deterministic approximation in block-barrier phase order.
* Split shared requests into at most 128-byte groups. Distinct 4-byte words
  at the same bank need additional waves. A single shared word read by
  several lanes takes one bank access. Atomic updates keep multiplicity.
  A `cp.async` has a global source and a shared destination.
* Count chains of register dependencies separately from address reuse.
  The optional `project.py` step attributes native instruction classes to
  the visited PTX lines using `nvdisasm -gp`. It checks the source digest,
  per-class issue and lane totals and branch splits. Predication, instruction
  motion, compiler-created loops and helper calls limit this estimate.
  The disassembly does not measure executed hardware instructions.
* Sites can also be supplied directly in a C++ harness with `grid.h`.
  Use one event per intended device instruction. An arbitrary C++ operator
  is not automatically one PTX instruction. [Counter tests](tests/probe.cpp)
  compare against explicit byte sets and analytical bank and warp cases.

See the CUDA [global memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
and [shared memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)
guidance for the hardware principles behind these counters.

## Estimate and limits

The [calibration](gb10.json) comes from exclusive GB10 microbenchmarks.
It contains observed device limits, cycle counts, bandwidth and launch
measurements and provenance hashes. No application timing or kernel name
enters calibration. The [estimator](gb10.py) uses 48 SMs and a measured
clock of 2.491 GHz. It rounds resident resources to allocation units and
limits waves by threads, registers and shared memory, including the 1 KiB
reservation. Theoretical residency agreed with the device occupancy
query for 36 tested configurations. It is not measured utilization.

The [roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf)
provides the starting point. Let `C` be the longest issue or execution
resource time and `M` the longest memory service time, including estimated
cache reuse and partial line use. An independent simultaneous memory and
arithmetic sweep gave an unhidden fraction `a` of about 0.222. The
calculation is

```text
mixed = max(C,M) + a * min(C,M)
kernel_us = launch_us + max(dispatch_us, latency_us, mixed)
serial_graph_us = sum(kernel_us)
```

The calibrated overlap is a single coefficient across all kernels. The
estimator does not infer a co-runner, clock throttling, a detailed cache
replacement sequence, arbitrary issue schedules or inter-block atomic
serialization. Tensor counter classes describe only the respective recorded
microbenchmarks. In particular the mixed INT4 class is not MXFP4.

Use only previously assembled, well-defined kernels with independent
blocks, complete warps and ordinary serial one-dimensional grids. No
cluster, overlapping launch, multi-stream or application latency claim.
The supported syntax is the explicit tables and checks in [decode.py](decode.py).
The reader handles one statement per line, selected typed register and
parameter declarations, fixed shared or external dynamic shared memory,
selected cache policies, integer and floating point operations, structured
branches, warp operations and synchronization. It refuses unknown forms
and mixed shared layouts. Grid dependency instructions have only their
serial meaning. The replay checks memory ranges, read-only allocations,
alignment, defined registers and a 20-million-instruction budget per lane.
It is not a PTX assembler, a race detector or a sandbox for untrusted code.
Use small inputs. Full per-lane traces can be large.
