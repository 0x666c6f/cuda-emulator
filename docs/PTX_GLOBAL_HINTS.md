# Eviction priorities, cache policies and prefetch sizes on global loads and stores

`ld.global` and `st.global` take qualifiers that tell a GB10 where to keep a line:
- `.L1::evict_normal`, `.L1::evict_unchanged`, `.L1::evict_first`, `.L1::evict_last`, `.L1::no_allocate`;
- `.L2::evict_normal`, `.L2::evict_first`, `.L2::evict_last`;
- `.L2::cache_hint` with a policy operand;
- on loads, a prefetch size `.L2::64B`, `.L2::128B` or `.L2::256B`.

They do not change the bytes. A spelling that ptxas 13.5 takes for `sm_121a` is lowered as the same access without
them. The policy operand is checked as for every cache hint ([cache policies](PTX_CREATEPOLICY.md)). `.weak` is the
default order. The emulator has no model of the caches.

## Which spellings ptxas takes

[tests/ptx_global_hints/forms.py](../tests/ptx_global_hints/forms.py) holds the 181,632 candidates: `ld` and `st`;
plain, `.weak`, `.volatile`, and `.relaxed`/`.acquire` (loads) or `.relaxed`/`.release` (stores) at four scopes; every
combination of the qualifiers above; 43 types (scalars, `v2`, `v4`, `b128`). ptxas 13.5 takes 33,275 of them, by
three rules that equal its answers on all 181,632:
- a store takes no prefetch size;
- `.volatile` takes no `.L1::` qualifier and no cache hint;
- `.L2::evict_*` goes only with `v4` of a 64-bit type.

## Scope

The translator takes the 10,835 accepted spellings whose access without the qualifiers it already lowers. That is
plain, `.weak` and `.volatile` in all 43 types, and `.relaxed`, `.acquire` and `.release` at `cta`, `gpu` and `sys` in
11 scalar types. Before this, main took 307 of the 33,275.

The other 22,440 accepted spellings stop by name, as their hint-free forms do. Those are ordered accesses at
`cluster` scope, or with 8-bit, vector or `b128` types. Spellings that ptxas refuses also stop by name. Spellings
that had a lowering of their own keep it.

## Evidence

- **GB10 (gpuq gate 2304, CUDA 13.5):** the generated `hints.cu` runs every in-scope spelling once, against fixed
  bytes. 8- and 16-bit values sit in 16-, 32- and 64-bit registers, and FP values in FP and integer registers, so
  sign and zero extension and truncation show. Its 346,720 bytes, and those of a mutant reading one `.s8` as `.u8`,
  were equal in two runs each.
- **`inline_ptx_global_hints` requires:**
  - the rule's accepted list to have ptxas's digest, and the translator to take exactly in-scope or accepted spellings;
  - the emulator's bytes to equal the GB10's and the independent model (`oracle.py`);
  - the mutant to change its one record;
  - eight spellings to stop by name;
  - a translator that reads signed elements as unsigned to be caught.
