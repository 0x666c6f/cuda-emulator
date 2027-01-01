# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
check.py digests OUT                            the lines of gb10.txt from what typed wrote on a GB10

st.async with a type and the 64-bit additions of red.async, against the digests of a GB10 and against cases.py. The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone.
Faults: three changes, each of which must show in the forms it concerns and in no other."""
import concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; SOURCE = HERE.parents[1]; ORDERS = "ascending", "descending", "seeded:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases); NAMES = cases["NAMES"]
FAULTS = {  # the file of the package, or None for the translated PTX, the change, and the forms where it shows
    "a signalling NaN of 32 bits becomes a quiet one": ("ptx_bulk.h", "  memcpy(held.v, value, bytes);\n", "  memcpy(held.v, value, bytes);\n  if (sizeof(Reg) == 4) for (auto& x : held.v) if ((x & 0x7FC00000u) == 0x7F800000u && (x & 0x3FFFFFu)) x |= 0x400000u;\n", {n for n in NAMES if n[:2] == "st" and n.endswith("32")}),
    "the two halves of v2.f64 change places": (None, "bytes.v2.f64 [%0+16], {%1, %2}", "bytes.v2.f64 [%0+16], {%2, %1}", {"st.async.v2.f64"}),
    "an addition of 64 bits loses the upper half": ("ptx_bulk.h", "inline void reduce_one(D to, typename T::Bits value, W word) {\n", "inline void reduce_one(D to, typename T::Bits value, W word) {\n  value = uint32_t(value);\n", {n for n in NAMES if n[:3] == "red"})}
bad = []


def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True, timeout=300)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def digests(data):
    size, rest = divmod(len(data), len(NAMES))
    return [f"{hashlib.sha256(data[i * size:(i + 1) * size]).hexdigest()} {n}" for i, n in enumerate(NAMES)] if not rest else []
def replaced(text, old, new):
    if text.count(old) != 1: sys.exit(f"{text.count(old)} times: {old}")
    return text.replace(old, new)
def program(work, cxx, config, moved, name, fault=None):
    out = work / name; out.mkdir(); core = moved / "include/cuda-emulator"; file, old, new = FAULTS[fault][:3] if fault else (None, "", "")
    if file: shutil.copytree(core, out / "core"); core = out / "core"; (core / file).write_text(replaced((core / file).read_text(), old, new))
    (out / "forms.inc").write_text(cases["forms"]()); (out / "sends.inc").write_text(cases["sends"]()); (out / "values.bin").write_bytes(cases["packed"](cases["make"]()))
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", "-DCUDA_EMU_CORE_TYPES_ONLY",
             f"-I{core}", f"-I{core}/include", f"-I{SOURCE}/tests/ptx_bulk", f"-I{out}"]
    run(*flags, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "typed.cu", "-o", out / "raw.ii")
    if fault and not file: (out / "raw.ii").write_text(replaced((out / "raw.ii").read_text(), old, new))
    run(sys.executable, "-IB", SOURCE / "tools/inline_ptx.py", out / "raw.ii", "-o", out / "low.ii", "--strict"); run(*flags, "-c", out / "low.ii", "-o", out / "main.o")
    run(cxx, "-pthread", out / "main.o", next(moved.rglob("libcuda_emulator_sim.a")), "-o", out / "program"); return out / "program"
def words(program, order="ascending"):
    out = program.with_name(f"out-{order}"); p = subprocess.run([program, program.with_name("values.bin"), out], capture_output=True, timeout=120, env={**os.environ, "CUDA_EMU_BLOCK_ORDER": order},
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)))
    return (out.read_bytes(), "") if not p.returncode else (b"", f"stops: {p.stderr.decode().strip()[-160:]}")


def main():
    cxx, build, config = sys.argv[1:4]; gb10 = [x for x in (HERE / "gb10.txt").read_text().splitlines() if x[0] != "#"]; rule = cases["expected"](cases["make"]())
    say("rule", digests(rule) == gb10, f"the {len(rule):,} bytes of the GB10, {len(NAMES)} forms")
    with tempfile.TemporaryDirectory(prefix="inline-ptx-typed-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        plain = pool.submit(program, work, cxx, config, moved, "plain"); faults = {n: pool.submit(program, work, cxx, config, moved, f"fault{i}", n) for i, n in enumerate(FAULTS)}
        for order in ORDERS: got, why = words(plain.result(), order); say(f"moved package, blocks {order}", got == rule and digests(got) == gb10, why or f"{sum(a == b for a, b in zip(digests(got), gb10))} of {len(NAMES)} forms as on the GB10")
        for n, f in faults.items(): got, why = words(f.result()); show = {a.split()[1] for a, b in zip(digests(got), gb10) if a != b}; say(f"fault, {n}", show == FAULTS[n][3], why or f"shows in {', '.join(sorted(show))}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__":
    if sys.argv[1] == "digests": print("\n".join(digests(pathlib.Path(sys.argv[2]).read_bytes())))
    else: main()
