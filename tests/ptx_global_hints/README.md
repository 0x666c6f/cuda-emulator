# Hinted global loads and stores

Eviction priorities (`.L1::evict_*`, `.L1::no_allocate`, `.L2::evict_*`), an L2 cache policy (`.L2::cache_hint`) and
prefetch sizes (`.L2::64B`, `.L2::128B`, `.L2::256B`) on `ld.global` and `st.global`, plain, `.weak`, `.volatile`
and ordered. They change where a GB10 keeps a line, not the bytes. [docs/PTX_GLOBAL_HINTS.md](../../docs/PTX_GLOBAL_HINTS.md)
has the rules and the scope.

- [forms.py](forms.py): the 181,632 candidate spellings, ptxas 13.5's rule for the 33,275 it takes for `sm_121a`
  (equal to ptxas on every one, `DIGEST`), and the 10,835 in scope.
- [generate.py](generate.py) writes `hints.cu`: each in-scope spelling once, against fixed bytes, with narrow and FP
  values in registers of each width that the access takes. `generate.py mutant.cu mutant` reads one `.s8` as `.u8`.
- [oracle.py](oracle.py): the 346,720 record bytes from PTX's rules, without the emulator.
- [check.py](check.py): the translator over all candidates, and the emulator's records against the GB10's
  (gpuq gate 2304, `gb10.json`), the model, the mutant, refused spellings and a wrong lowering.

```sh
python3 generate.py hints.cu && nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -DHINTS='"hints.cu"' run.cu -o run && ./run && sha256sum hints.bin
```
