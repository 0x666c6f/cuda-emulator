# SPDX-License-Identifier: Apache-2.0
"""python3 -IB permissive.py COMPILER   check.cpp compiles with the headers as they are, and not with declarations that say yes too often."""
import concurrent.futures, pathlib, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"
LOADS, STORES = "static inline T name(const T* ptr) {", "static inline void name(T* ptr, T value) {"
LDG, LOAD, STORE = (f"a template can ask for {n} otherwise than in CUDA" for n in ("__ldg", "a load with a hint", "a store with a hint"))
FAULTS = {
    "as they are": ("cache_hints.h", LOADS, LOADS, set()),
    "loads of volatile memory": ("cache_hints.h", LOADS, "static inline T name(const volatile T* from) { const T* ptr = const_cast<const T*>(from);", {LOAD}),
    "stores to const memory": ("cache_hints.h", STORES, "static inline void name(const T* to, T value) { T* ptr = const_cast<T*>(to);", {STORE}),
    "stores to volatile memory": ("cache_hints.h", STORES, "static inline void name(volatile T* to, T value) { T* ptr = const_cast<T*>(to);", {STORE}),
    "__ldg of volatile memory": ("cuda_emu.h", "::value && !std::is_volatile_v<T>, T> __ldg(", "::value, T> __ldg(", {LDG}),
}


def said(folder, name):
    file, old, new, _ = FAULTS[name]; core = pathlib.Path(folder, name.replace(" ", "-")); shutil.copytree(EMU, core); text = (core / file).read_text()
    if text.count(old) != 1: sys.exit(f"{name}: not in {file}")
    (core / file).write_text(text.replace(old, new))
    p = subprocess.run([sys.argv[1], "-std=c++17", "-w", f"-I{core}", f"-I{core}/include", "-fsyntax-only", HERE / "check.cpp"], capture_output=True, text=True, timeout=300)
    return {m for m in (LDG, LOAD, STORE) if m in p.stderr}, p


bad = 0
with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(2) as pool:
    for name, (got, p) in zip(FAULTS, pool.map(lambda n: said(folder, n), FAULTS)):
        good = got == FAULTS[name][3] and (p.returncode != 0) == bool(got); bad += not good
        print(f"{name}: {', '.join(sorted(got)) or 'compiles' if good else 'NOT AS EXPECTED ' + p.stderr[-1500:]}")
# As in CUDA, the names are no templates.
CALL = '#define CUDA_EMU_ENABLE_CACHE_HINTS\n#include "cuda_builtins.h"\nint call(const int* p) { return %s(p); }\n'
for call, taken in (("__ldcg", True), ("__ldcg<int>", False)):
    p = subprocess.run([sys.argv[1], "-std=c++17", "-w", f"-I{EMU}", f"-I{EMU}/include", "-fsyntax-only", "-x", "c++", "-"], input=CALL % call, capture_output=True, text=True, timeout=300)
    bad += (p.returncode == 0) != taken; print(f"{call}(p): {'compiles' if p.returncode == 0 else 'refused'}")
sys.exit(bad != 0)
