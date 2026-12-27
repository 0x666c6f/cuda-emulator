"""Reject faulty copies of the two K03 opt-ins, and hold each to its switch."""

from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
BITS = "return emu::bits<float>(v);"
TRAP = '[[noreturn]] static inline void __trap() { emu::stop("the kernel called __trap"); }'
AT = "(block 1.0.0, thread 39, warp 1, lane 7)\n"
HOST = "(block 0.0.0, thread 0, warp 0, lane 0)\n"
SWITCHES = {"SPARKPLUG_EMU_INT_AS_FLOAT": "float __int_as_float(int v) { return v ? 1.0f : 0.0f; }",
            "SPARKPLUG_EMU_TRAP": "void __trap() {}"}


def verify(folder):
    core = folder / "emu"
    shutil.copytree(EMU, core)
    header = core / "cuda_builtins.h"
    text = header.read_text()
    flags = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
             "-fno-extern-tls-init", "-ffp-contract=off", f"-I{core}", f"-I{core / 'include'}"]
    obj = folder / "scheduler.o"
    subprocess.run([*flags, "-c", core / "cuda_emu.cpp", "-o", obj], check=True)

    def check(label, old, new, mode, code, stderr):
        if text.count(old) != 1:
            raise SystemExit(f"{label}: expected its text exactly once")
        header.write_text(text.replace(old, new))
        exe = folder / label
        subprocess.run([*flags, HERE / "check.cpp", obj, "-o", exe], check=True)
        r = subprocess.run([exe, mode], capture_output=True, text=True, timeout=10)
        if (r.returncode, r.stdout, r.stderr) != (code, "", stderr):
            raise SystemExit(f"{label}: exit {r.returncode}, stdout={r.stdout!r}, stderr={r.stderr!r}")
        print(label, r.returncode, r.stderr.rstrip())

    value = "int_as_float"
    check("converted", BITS, "return (float)v;", value, 1, "number 0: 0x1.fcp+29, not 0x1p+0\n")
    check("no_sign", BITS, "return emu::bits<float>(v & 0x7fffffff);", value, 1, "number 1: 0x1p+0, not -0x1p+0\n")
    check("flushed", BITS, "return v & 0x7f800000 ? emu::bits<float>(v) : 0.0f;", value, 1, "number 2: 0x0p+0, not 0x1p-149\n")
    check("zero_sign", BITS, "return emu::bits<float>(v) + 0.0f;", value, 1, "word 80000000: 00000000\n")
    check("one_nan", BITS, "return emu::result(emu::bits<float>(v));", value, 1, "word 7fc00000: 7fffffff\n")
    check("ignored", TRAP, "static inline void __trap() {}", "trap_kernel", 2, "went on\n")
    check("one_thread", TRAP, "static inline void __trap() { if (emu::B.cur) emu::yield(emu::DONE); }", "trap_kernel", 2, "went on\n")
    check("as_ptx", TRAP, "[[noreturn]] static inline void __trap() { emu::no_instruction(); }", "trap_kernel", -6,
          "cuda_emu: an instruction the emulator does not have " + AT)
    check("original", BITS, BITS, value, 0, "")
    check("original_trap", TRAP, TRAP, "trap_kernel", -6, "cuda_emu: the kernel called __trap " + AT)
    check("original_host", TRAP, TRAP, "trap_host", -6, "cuda_emu: the kernel called __trap " + HOST)

    # A caller's own definition compiles unless that name's switch is on; the other switch does not matter.
    header.write_text(text)
    for name, own in SWITCHES.items():
        for on in ([], *([s] for s in SWITCHES), list(SWITCHES)):
            source = folder / "own.cpp"
            source.write_text("".join(f"#define {s}\n" for s in on) + f'#include "cuda_builtins.h"\n{own}\n')
            r = subprocess.run([*flags, "-fsyntax-only", source], capture_output=True, text=True, timeout=60)
            said = "redefinition" in r.stderr or "was declared" in r.stderr
            if (r.returncode != 0, said) != (name in on, name in on):
                raise SystemExit(f"{own} with {on}: exit {r.returncode}\n{r.stderr}")
        print("free without its switch:", own.split("(")[0])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
