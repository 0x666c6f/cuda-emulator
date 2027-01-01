# Launches and graph nodes with attributes

`cudaLaunchKernelEx`, `cudaLaunchCooperativeKernel`, kernels with `__cluster_dims__`, `cudaGraphKernelNodeSetAttribute` and the driver's calls of the same kind, at once and into a stream that records a graph. The three programs print the same lines on a GB10 and on the emulator.

    nvcc -std=c++17 -arch=sm_121a tests/launch_attributes/launches.cu -o launches && ./launches                  # launches.gb10.txt; nodes.cu gives nodes.gb10.txt
    python3 tools/emu_nvcc.py -std=c++17 tests/launch_attributes/launches.cu -o launches && ./launches
    nvcc -std=c++17 -arch=sm_121a -ptx tests/launch_attributes/module.cu -o module.ptx                           # nvcc 13.5
    ptxas -m64 -arch=sm_121a module.ptx -o module.cubin && g++ -std=c++17 driver.cpp -lcuda && ./a.out module.cubin  # driver.gb10.txt. The emulator takes module.ptx

| Part | What it does |
|---|---|
| `replay` | `launches.cu`, 196 lines: each attribute with eight values, clusters and preferred ones, cooperative launches and what they refuse, the numbers of `this_grid()`, declared clusters, events. `nodes.cu`, 247 lines: what a node says and takes, what a recorded launch becomes, edges with ports, changes of executable graphs. The two went through objects of `nvcc` too, with the same lines |
| `driver` | 105 lines: `cuLaunchKernelEx`, `cuLaunchCooperativeKernel` and nodes with kernels of a PTX module, and the clusters that `cuFuncSetAttribute` asks of a kernel |
| `stops` | what the emulator refuses and a GB10 does, each with its reason |
| `faults` | seven wrong rules in the library, each of which changes only lines that it touches |

What the GB10 showed (driver 580), and CUDA's text does not say:

- **Values of a launch:** a priority is cut to -5 to 0 without an error, and any number means cooperative but 0. Error 1 comes for a policy above 2, a domain above 1, a map above 3, a carveout outside 0 to 100, and the attributes 3, 15, 17, 18 and 19. A node takes any policy.
- **What a node says:** 1, 2, 4, 5, 8, 9, 10, 13 and 14 have a value, and only its bytes are written. 16 can be set and not read. A launch that is recorded gives its node the policy 1, the priority of the stream, and the clusters that the kernel declares. An added node says nothing about declared clusters, and runs with them.
- **Clusters:** three zeros are none, and one zero is refused with 912, as are clusters that do not divide the grid and a dimension that the kernel has not declared. A preferred dimension needs one beside it, of which it is a multiple with the same z. Up to 12 blocks the kernel had the preferred clusters in each launch here. With 24 the context ended with 719, so the emulator stops above 12.
- **Cooperative:** 48 times the blocks that one processor holds is the limit, then 720 comes, also for too much shared memory, which gives 1 in other launches.
- **`this_grid().is_valid()`** is false until the program has its first cooperative launch, and then true in every launch. Here it is true in cooperative ones only.
- **A recording** ends with 901 behind a launch with a wrong grid, block, shared memory or cluster. Wrong attributes, arguments and events leave it as it is, also a preferred dimension with one zero.
- **A list of nodes or edges** with room for none gives 1.
- **Edges:** port 1 with type 1 and port 2 with type 0 or 1 lead from a kernel, and type 1 only to a kernel. `cudaLaunchAttributeProgrammaticStreamSerialization` gives port 1 to the edges that come from kernels.
- **A node that kernels may change:** a recorded launch writes its handle into the attribute, which must have none before.
- **`cudaGraphExecUpdate`** takes another priority, policy and carveout. Cooperative or not gives 910 and result 8. **Other clusters give success, and the kernel then runs with a mix:** the clusters are new, and the numbers in them old. The emulator stops there with the reason.
- **`cuFuncSetAttribute`:** width, height and depth hold each for itself. A launch without clusters takes all three, so it fails with 912 as long as one is zero. Nobody changes them for a kernel that declares its clusters, nor whether clusters must be given.

The order of `cudaTriggerProgrammaticLaunchCompletion` and the kernel behind it is open, so the programs sort the numbers of their kernels. Here a kernel is over before the next one starts.
