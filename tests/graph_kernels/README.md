# Kernels in CUDA graphs

`program.cu` prints the same 68 lines on a GB10 and on the emulator (`gb10.txt`, three runs with the same bytes):

    nvcc -std=c++17 -arch=sm_121a -fmad=false tests/graph_kernels/program.cu -o program && ./program
    python3 tools/emu_nvcc.py -std=c++17 -fmad=false tests/graph_kernels/program.cu -o program && ./program

| Part | What it does |
|---|---|
| added | three kernels as nodes: a template, one with a structure by value, one with `extern __shared__` memory. The program changes its arguments after that, asks for them, changes nodes of the graph and of the executable one, switches one off, puts in another function, copies the graph, makes it a child, and updates the executable graph |
| recorded | launches with `<<<...>>>` and `cudaLaunchKernel` into a stream that records, two streams that part and meet, and launches beside a stream that records in every mode |
| wrong | nodes and launches that CUDA refuses, with their errors |

What the GB10 showed:

- A node has its own copy of the arguments. `cudaGraphKernelNodeGetParams` points to it.
- A launch that is wrong spoils the recording: the next one gives 901, and `cudaStreamEndCapture` gives 901 and no graph.
- A launch into the legacy stream gives 906 while a stream records that was not made with `cudaStreamNonBlocking`, in all three modes, and spoils that recording. Other streams run at once.
- `cudaLaunchKernel` with a function of the host gives 400, and a node with one gives 1.

**How the emulator knows a kernel by its address:** `tools/launch_syntax.py` puts one line into each `__global__` function, and `emu/kernel_types.h` then has the types of its parameters as soon as the program names the kernel. A kernel with an unnamed parameter, or behind a `requires` clause, is known only from a launch that names it. `stops`: a launch into a recording stream whose types come from arguments that are not exactly the parameters. `faults`: two changes of `kernel_types.h`.

Not here: kernel nodes with `extra` in place of `kernelParams` (801), and memory of a graph that is freed outside of it, which stays with the runtime.
