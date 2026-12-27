"""Which inline PTX and which __trap can Sparkplug's K03 and K04 kernels still reach under the adapter?

    python3 -IB tests/k04_e4m3/closure.py SPARKPLUG_GIT_REPOSITORY

In a copy of the emulator each `asm` and each `__trap` calls an undefined function that names its file and line. The
compiler's assembly then gives the calls from every kernel down to them. A template's constant branches are gone by then;
any other branch counts as reachable. Fails if a list is not the one below."""

from collections import defaultdict
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, ROOT, compiler, includes, run, sparkplug

TAG = """
namespace emu {
constexpr unsigned file_id(const char* path) {
  unsigned h = 2166136261u;
  for (; *path; path++) h = *path == '/' ? 2166136261u : (h ^ (unsigned char)*path) * 16777619u;
  return h;
}
template <unsigned File, int Line> void ptx_site();
}
#define PTX_SITE emu::ptx_site<emu::file_id(__FILE__), __LINE__>()
#define __trap() PTX_SITE
#define asm(...) PTX_SITE
#define volatile(...) ("" : : "r"((PTX_SITE, 0)))
"""
K03 = ROOT / "tests/k03_primitives/kernel.cpp"
ARCH = "-D__CUDA_ARCH_SPECIFIC__=1210"
LINEAR, BATCH = ['-DSOURCE="k03_linear.cu"', "-DREGION=region"], ['-DSOURCE="k03_batch.cu"', "-DREGION=region", "-DBATCH"]
EPILOGUE = "common.cuh:83 common.cuh:84 common.cuh:102 "
GEMM = "k03_linear.cu:168 k03_linear.cu:355 k03_linear.cu:426 k03_linear.cu:613 k03_linear.cu:619 k03_linear.cu:688"
HINTS = " spk_l2hint.cuh:26 spk_l2hint.cuh:44 spk_l2hint.cuh:49"
NO_HINTS = "#define SPK_L2HINT_K03 0"
UNITS = {"k03_linear.cu": (K03, LINEAR, EPILOGUE + GEMM),
         "k03_batch.cu": (K03, BATCH, "k03_batch.cu:51 k03_batch.cu:117"),
         "k03_linear.cu, L2 hints": (K03, [*LINEAR, "-DHINTS"], EPILOGUE + GEMM + HINTS),
         "k03_batch.cu, L2 hints": (K03, [*BATCH, "-DHINTS"], "k03_batch.cu:51 k03_batch.cu:117" + HINTS),
         "k04_fp8.cu, sm_121a": (HERE / "kernel.cpp", [ARCH], EPILOGUE + "common.cuh:165 fp8.cuh:190 fp8.cuh:204 fp8.cuh:220"),
         "k04_fp8.cu, plain compute_121": (HERE / "kernel.cpp", [], EPILOGUE + "common.cuh:165 fp8.cuh:196 fp8.cuh:211 fp8.cuh:223"),
         "k04_fp8.cu, converted": (HERE / "kernel.cpp", [ARCH, "-DCONVERT"], EPILOGUE + "common.cuh:165 fp8.cuh:190 fp8.cuh:204"),
         "k04_fp8.cu, converted and filled": (HERE / "kernel.cpp", ["-DCONVERT", "-DFILL"], EPILOGUE + "fp8.cuh:196 fp8.cuh:211")}


def file_id(name):
    h = 2166136261
    for c in name.encode():
        h = (h ^ c) * 16777619 & 0xFFFFFFFF
    return h


def statement(lines, at):
    """The site's PTX, or its __trap. A statement over several lines can carry the number of any of them."""
    while at and not re.search(r"\basm\b|__trap\(\)", lines[at - 1]):
        at -= 1
    text = "\n".join(lines[at - 1:at + 4])
    found = re.search(r'\basm\b[^"]*"((?:[^"\\]|\\.)*)"', text)
    return at, "__trap()" if "__trap()" in lines[at - 1] else found[1].replace("\\n", " ").split(" {%")[0].strip()


def graph(assembly):
    """Function -> the functions its body names."""
    bodies, name = defaultdict(set), None
    for line in assembly.splitlines():
        if m := re.match(r"\s*\.type\s+(\S+),\s*[%@]function", line):
            name = m[1]
        elif re.match(r"\s*\.size\s", line):
            name = None
        elif name:
            bodies[name].update(re.findall(r"_Z\w+(?:\.\w+)*", line))
    return bodies


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: closure.py SPARKPLUG_GIT_REPOSITORY")
    with tempfile.TemporaryDirectory(prefix="k04-closure-") as temp:
        out = Path(temp)
        emulator, crate = out / "emulator", sparkplug(sys.argv[1], out)
        for folder in ("emu", "adapters"):
            shutil.copytree(ROOT / folder, emulator / folder)
        traps = emulator / "emu/ptx_traps.h"
        text = traps.read_text()
        for define in ("#define asm(...) emu::no_instruction()\n", '#define volatile(...) ("" : : "r"((emu::no_instruction(), 0)))\n'):
            if text.count(define) != 1:
                sys.exit("FAIL ptx_traps.h is not the one this script knows")
            text = text.replace(define, "")
        traps.write_text(text.replace("\n#endif", TAG + "\n#endif"))
        files = {file_id(p.name): p for p in (crate / "kernels").iterdir()}
        for unit, (source, options, expected) in UNITS.items():
            tagged = out / "unit.cpp"
            tagged.write_text(source.read_text().replace("#define SPARKPLUG_EMU_TRAP\n", "").replace(NO_HINTS, f"#ifndef HINTS\n{NO_HINTS}\n#endif"))
            compiler("-O1", "-fno-inline", "-w", *options, f"-I{HERE}", *includes(emulator, crate), "-S", tagged, "-o", out / "unit.s")
            calls = graph((out / "unit.s").read_text())
            names = sorted(calls)
            plain = dict(zip(names, run("c++filt", *names, text=True).stdout.splitlines()))
            sites = defaultdict(set)
            for root in names:
                kernel = re.match(r"(?:void )?\(anonymous namespace\)::(k_\w+)", plain[root])
                if not kernel or "::{lambda" in plain[root]:
                    continue
                seen, todo = set(), [root]
                while todo:
                    f = todo.pop()
                    if f in seen:
                        continue
                    seen.add(f)
                    if m := re.match(r"_ZN3emu8ptx_siteILj(\d+)ELi(\d+)EEEvv", f):
                        path = files[int(m[1])]
                        line, ptx = statement(path.read_text().splitlines(), int(m[2]))
                        sites[path.name, line, ptx].add(kernel[1])
                    todo += calls.get(f, ())
            print(f"== {unit}: {len(sites)} sites")
            for (name, line, ptx), kernels in sorted(sites.items()):
                print(f"{name}:{line} | {ptx} | {', '.join(sorted(kernels))}")
            if {f"{name}:{line}" for name, line, _ in sites} != set(expected.split()):
                sys.exit(f"FAIL {unit}: expected {expected}")


if __name__ == "__main__":
    main()
