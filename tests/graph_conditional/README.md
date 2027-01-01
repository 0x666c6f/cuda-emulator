# Conditional nodes of CUDA graphs

A conditional node holds graphs, its bodies, and runs them by a value that a kernel gives: IF (with ELSE), WHILE and SWITCH. The three programs print the same lines on a GB10 and on the emulator.

    nvcc -std=c++17 -arch=sm_121a -fmad=false tests/graph_conditional/program.cu -o program && ./program          # gb10.txt, and `./program "too early"` and its like: alone.gb10.txt
    python3 tools/emu_nvcc.py -std=c++17 -fmad=false tests/graph_conditional/program.cu -o program && ./program
    nvcc -std=c++17 -arch=sm_121a -ptx tests/graph_conditional/module.cu -o module.ptx                            # nvcc 13.5
    ptxas -m64 -arch=sm_121a module.ptx -o module.cubin && g++ -std=c++17 driver.cpp -lcuda && ./a.out module.cubin  # driver.gb10.txt. The emulator takes module.ptx

| Part | What it does |
|---|---|
| `replay` | 89 lines: the three kinds with values up to 2^32 - 1, loops in loops, start values, kernels that give a value from many threads, what a body may hold, questions about nodes, changes and updates of the executable graph, bodies that a stream records. Then six programs with a handle in the wrong place, four of them faults |
| `driver` | 19 lines: the same nodes through `cuGraphAddNode`, with kernels of a PTX module, arguments in one block of memory (`extra`), and launches into a stream that records |
| `faults` | four wrong rules in the runtime, each of which changes only lines that it touches |

What the GB10 showed, and CUDA's text does not say:

- **A handle is a number of its graph,** from 1 on. A body shares the numbers of the outermost graph. The handle of another graph is taken if this graph has made as many, and is then its own handle with that number.
- **The value belongs to the executable graph.** Only a kernel of the graph that runs can give it. A launch before, between or after launches of the graph, or a kernel of another graph, is a fault (700). The emulator stops there with the reason.
- **`cudaGraphCondAssignDefault`** sets the start value once for a launch, and not each time around an outer loop. Without it the value of the launch before stays. The first launch finds what was in the memory: the emulator takes the start value there, and the test does not ask.
- **IF** takes one or two bodies, **WHILE** one, **SWITCH** any number from 1 on. A value behind the last body of a SWITCH runs none.
- **A body** takes kernels, empty nodes, child graphs, copies, memory sets and conditional nodes. Others are added without an error, and `cudaGraphInstantiate` then gives 1, with result 3 and the node.
- **801:** a copy of such a graph, the graph or a body as a child, a second executable graph while the first is there, an executable graph of a body, and new parameters for the node itself.
- **`cudaGraphExecUpdate`** changes the kernels in the bodies and the handle. Another kind or number of bodies gives result 6, a longer body result 2, and nothing has changed then.
- **`cudaStreamEndCapture`** works with a null pointer for the graph.

Not compared: `cudaGraphNodeGetParams`, as the driver of the GB10 (580) is older than the function and gives 36. The emulator gives the handle, the kind, and the bodies.
