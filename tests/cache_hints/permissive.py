# SPDX-License-Identifier: Apache-2.0
"""python3 -IB permissive.py COMPILER   check.cpp compiles with the headers as they are, and not with declarations that say yes too often."""
import concurrent.futures, pathlib, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"
HINTS = "loadable<T>::value && !std::is_const_v<T> && !std::is_volatile_v<T>;"
LDG, LOAD, STORE = (f"a template can ask for {n} otherwise than in CUDA" for n in ("__ldg", "a load with a hint", "a store with a hint"))
FAULTS = {
    "as they are": ("cuda_builtins.h", HINTS, HINTS, set()),
    "hints to volatile memory": ("cuda_builtins.h", HINTS, "loadable<T>::value && !std::is_const_v<T>;", {LOAD, STORE}),
    "stores to const memory": ("cuda_builtins.h", HINTS, "loadable<T>::value && !std::is_volatile_v<T>;", {STORE}),
    "hints to both": ("cuda_builtins.h", HINTS, "loadable<T>::value;", {LOAD, STORE}),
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
sys.exit(bad != 0)
