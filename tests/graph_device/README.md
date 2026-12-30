# Graphs that kernels launch, and nodes that they change

A kernel can launch an executable graph (`cudaGraphLaunch`), ask for the one that runs it (`cudaGetCurrentGraphExec`), and change a kernel node of a graph (`cudaGraphKernelNodeSetParam`, `SetGridDim`, `SetEnabled`, `UpdatesApply`). The three programs print the same lines on a GB10 and on the emulator.

    nvcc -std=c++17 -arch=sm_121a -fmad=false tests/graph_device/launch.cu -o launch && ./launch                # launch.gb10.txt; update.cu gives update.gb10.txt
    python3 tools/emu_nvcc.py -std=c++17 -fmad=false tests/graph_device/launch.cu -o launch && ./launch
    nvcc -std=c++17 -arch=sm_121a -ptx tests/graph_device/module.cu -o module.ptx                               # nvcc 13.5
    ptxas -m64 -arch=sm_121a module.ptx -o module.cubin && g++ -std=c++17 driver.cpp -lcuda && ./a.out module.cubin  # driver.gb10.txt. The emulator takes module.ptx

| Part | What it does |
|---|---|
| `replay` | `launch.cu`, 55 lines: tails, graphs beside others and siblings, a graph that launches itself 300 times, refused launches, 125 graphs at once, and what a graph for the device may hold. `update.cu`, 86 lines: 17 changes, by a kernel before the node and by one behind it, and what the functions of the host say of such a node |
| `driver` | 26 lines: both through the driver, with kernels of a PTX module |
| `faults` | four wrong rules in the runtime, each of which changes only lines that it touches |

What the GB10 showed, and CUDA's text does not say:

- **`cudaGraphLaunch` of a kernel gives 1** without a graph, for a graph without `cudaGraphInstantiateFlagDeviceLaunch`, for one that is not on the device (`cudaGraphInstantiateFlagUpload`, `cudaGraphUpload` or one launch by the host put it there), for a stream that is none of the three, and for a graph that waits or runs. Only the graph itself may be its own tail, once in a run.
- **120 graphs** can be launched beside one graph, forgotten ones and siblings together. The next launch gives 1. Tails have no such number: 125 went.
- **Tails** run in the order of their launches, when the graph and all beside it are over. What a tail launches as its tail comes before the next one.
- **`cudaGetCurrentGraphExec`** gives the graph only if it was made for the device, else 0. The graph whose kernel launches need not be.
- **A graph for the device** holds kernels, copies, memory sets and graphs of these. With another node `cudaGraphInstantiate` gives 1, result 3 and the node (no node if it lies in a child graph), and with no node at all result 1.
- **A launch by a kernel outside a graph:** the host's launch of such a kernel gives 801. The emulator hears of it at the call and stops there with the reason.
- **A changed node** stays changed, for the launch that runs and all later ones. No upload is necessary, and the kernel need not be in a graph. An offset with a size behind the last parameter, no value, a grid with a zero or more than 65,535 in y, and a field without a name give 1; no bytes give 0. An array changes all or nothing.
- **The host** sees the old parameters of such a node, and may set new ones. 801 comes for a second executable graph, `cudaGraphExecUpdate`, a copy, its attributes to or from another node, and its end.

Graphs beside others have no order on a GB10, so the programs sort the numbers of their kernels. The emulator runs such a graph as soon as the kernel that launched it is over.
