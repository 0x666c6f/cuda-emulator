# Indirect calls of PTX modules

The six modules `case*.ptx` (synthetic, from the reproducer of Frontier Inference & Speculative R&D) are loaded with
`cuModuleLoadData` and run on one thread by [load.cpp](load.cpp). A GB10 ran the cubins that `ptxas` 13.5 made of them
for `sm_121a` (gpuq gate 2675, driver 580.196.07, two runs equal; its driver does not take PTX 9.5 as such): [gb10.txt](gb10.txt).

| Case | Call | GB10 | Emulator |
|---|---|---|---|
| case0 | direct | word 6 | word 6 |
| case3 | through a register, `.callprototype`, target `f32` | word 6 | word 6 |
| case7 | through a register, `.calltargets f32`, target `f32` | word 6 | word 6 |
| case6 | `.callprototype` of `.b32`, target the `.b64` function `f64` | word 5 | stops: PTX leaves the mismatch undefined |
| case8 | `.calltargets f32`, target `f64` | 700 | stops by name, naming the 700 |
| case9 | `.callprototype`, the register holds a data address | 700 | stops by name, naming the 700 |

`tools/ptx_module.py` compares the register with the functions of the module that the call may reach (those of
`.calltargets`, or all with a `.callprototype`), checks their sizes against the prototype when the module is translated,
and calls only such a function. The register is never taken for an address of the host.

| Part | Holds |
|---|---|
| `calls` | the six cases as in the table |
| `faults` | three changes of the tool: `.calltargets` not looked at (case8 changes), sizes not compared (case6), values that reach no function let through to the first one (case8, case9). Each changes its cases and no other |
| `host` | the C++ of the five indirect calls has no cast of the register to a function and compares it with the functions |

Not there: the error 700 itself. The emulator has no sticky error of a context for a fault in a kernel, so the process
stops with the reason, as for the other faults of [docs/PTX_MODULES.md](../../docs/PTX_MODULES.md).
