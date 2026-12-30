"""Inject the three retained controls into private installed package copies."""
from pathlib import Path
import json
import shutil
import subprocess as sp
import sys

fixture, prefix, output, config = sys.argv[1:]
fixture, prefix, output = (Path(s).resolve() for s in (fixture, prefix, output))
cases = {
    "wrong-sign": (
        "return __dp4a(int(emu::integer::dot_bytes(a)), int(emu::integer::dot_bytes(b)), c);",
        "return __dp4a(emu::integer::dot_bytes(a), emu::integer::dot_bytes(b), uint32_t(c));"),
    "wrong-half": (
        "return __dp2a_hi(emu::integer::dot_shorts(a), emu::integer::dot_bytes(b), c);",
        "return __dp2a_lo(emu::integer::dot_shorts(a), emu::integer::dot_bytes(b), c);"),
    "wrong-byte": (
        "(uint32_t(uint8_t(v.z)) << 16) | (uint32_t(uint8_t(v.w)) << 24)",
        "(uint32_t(uint8_t(v.w)) << 16) | (uint32_t(uint8_t(v.z)) << 24)"),
}
for name, (old, new) in cases.items():
    mutated = output / f"{config}-{name}-prefix"
    build = output / f"{config}-{name}-consumer"
    shutil.copytree(prefix, mutated)
    header = mutated / "include/cuda-emulator/integer.h"
    text = header.read_text()
    assert text.count(old) == 1
    header.write_text(text.replace(old, new))
    sp.run(["cmake", "-G", "Unix Makefiles", "-S", fixture, "-B", build, f"-DCMAKE_PREFIX_PATH={mutated}",
            f"-DCMAKE_BUILD_TYPE={config}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF", "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF"],
           check=True, stdout=sp.DEVNULL)
    sp.run(["cmake", "--build", build], check=True, stdout=sp.DEVNULL)
    commands = json.loads((build / "compile_commands.json").read_text())
    assert len(commands) == 1 and str(mutated / "include/cuda-emulator") in commands[0]["command"]
    deps = build / "CMakeFiles/vector_dot_replay.dir/cpu.cpp.o.d"
    assert str(header) in deps.read_text()
    assert str(mutated / "lib") in deps.with_name("link.txt").read_text()
    r = sp.run(["ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error"],
               capture_output=True, text=True)
    assert r.returncode == 8 and "nominal: checked 1924584 words, mismatches" in r.stdout, r.stdout + r.stderr
    sp.run([sys.executable, "-IB", fixture / "check.py", build / "vector_dot_replay", name], check=True)
    print(f"{config} installed CTest rejected {name}", flush=True)
