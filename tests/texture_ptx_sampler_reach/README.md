# Whether a GB10 runs texture PTX with a sampler of its own

[sampler.cu](sampler.cu) loads three PTX modules through the driver (`cuModuleLoadDataEx`) and the runtime (`cudaLibraryLoadData`, `cudaLibraryGetKernel`, `cudaLaunchKernel`), and launches their kernel on a 4 by 4 array of floats:

- `.target sm_121a, texmode_independent` with `tex.2d.v4.f32.f32 {...}, [t, s, {x, y}]`, where `t` and `s` are `.u64` parameters, plus `txq.filter_mode` of `s` and `txq.width` of `t`. It is launched with texture objects of point and linear filtering in `t` and `s`, and with 0 in `s`.
- `texmode_independent` with module-scope `.global .texref tr` and `.global .samplerref sr = {...}`, `tex.2d ... [tr, sr, {x, y}]` and `txq.filter_mode` of `sr`.
- The default unified mode with a module-scope `.global .texref tr` and `tex.2d ... [tr, {x, y}]`, bound with `cuModuleGetTexRef`, `cuTexRefSetArray`, `cuTexRefSetFormat` and `cuTexRefSetFilterMode`.

[gb10.txt](gb10.txt) is its output on a GB10 (`sm_121`, CUDA 13.5, built and run through gpuq with `Shared/fleet-ops/gb10-probe`, jobs 2918 and 2919, the same in both). What it shows:

- **Independent mode with texture objects does not run.**
  - The module loads and has its kernel `k`, with 12 registers.
  - The first `cuLaunchKernel` returns `CUDA_ERROR_NOT_FOUND` (500), and `cudaLaunchKernel` through a library returns 500 too. Every later `cuLaunchKernel` returns `CUDA_ERROR_UNKNOWN` (999), whatever is in `s`: a point or linear texture object, or 0.
  - The context stays usable.
- **Independent mode with `.texref` and `.samplerref` does not load.** `cuModuleLoadDataEx` returns 500; a library loads lazily and its launch returns 500. CUDA 13.5 has no call that binds a `.samplerref`.
- **The unified `.texref` runs.** The module loads, `cuModuleGetTexRef` and the `cuTexRefSet*` calls return 0, and the read at (1.5, 0.5) with a linear filter gives 2.0, texel (1, 0). It also launches through the runtime library.

So the 1,684 texture forms of `texmode_independent` that ptxas takes for sm_121a cannot run from CUDA 13.5 on a GB10 (Shared/backlog/EMU-TEXTURE-PTX-FORMS-REMEASURE-01, row 1). docs/CUDA_SCOPE.md records this; they stay in the denominator until the supervisor accepts the exclusion. This folder has no CTest: it is the evidence of that note, not a replay.
