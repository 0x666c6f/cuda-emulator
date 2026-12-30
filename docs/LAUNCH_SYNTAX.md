# Launches in unchanged source

`kernel<<<grid, block, bytes, stream>>>(arguments)` is no C++. [tools/launch_syntax.py](../tools/launch_syntax.py) replaces it in the preprocessed source, so a `.cu` file with launches compiles as it is. Opt-in, outside API 1.

```sh
flags="-std=c++17 -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -pthread -Iemu -Iemu/include"
g++ $flags -include nvcc.h -include launch_syntax.h -x c++ -E program.cu -o program.ii
python3 tools/launch_syntax.py program.ii -o lowered.ii
g++ $flags -c lowered.ii -o program.o
g++ -pthread program.o $(python3 tools/shared_memory.py program.o) -lcuda_emulator_sim -o program
```

With [inline PTX](INLINE_PTX.md) preprocess with `-P -DCUDA_EMULATOR_TRANSLATE_PTX` and run `tools/inline_ptx.py` behind this tool. 
**What it takes:** a launch in every place of an expression: in macros, loops without braces, `? :`, templates and other launches' arguments, over several lines too. The kernel can be a function, an overload, a template with all, some or none of its types, a pointer,
an element of a table, a member of an object, or a name in a namespace. Conversions, arguments in braces, `0` for a pointer, defaults and packs are as in a call. `static __global__` and `extern "C" __global__` compile.

**What happens is what a GB10 does,** [measured](../tests/launch_syntax/README.md):

- The configuration, then the arguments are evaluated, each once, also if the launch fails.
- A block of more than 1,024 threads, more than 49,152 bytes of shared memory, or no block at all launches nothing. `cudaGetLastError()` then gives `cudaErrorInvalidValue`, and stays so until it is asked.
- Each thread has parameters of its own.
- A grid alone, `kernel<<<grid>>>(...)`, launches a kernel of [tiles](TILE_CXX.md).

**What differs:** a launch is over when it returns. So streams have an order that CUDA allows, and time in them means nothing. An invalid stream gives its error.

**What is refused, with file and line:** `<<<` without `>>>(` behind it, and one without a name in front.

**In a kernel** the same syntax launches [from there](CUDA_SCOPE.md), as with `nvcc -rdc=true`. A kernel of tiles is not launched from a kernel.
