from pathlib import Path
import shutil
import subprocess as sp
import sys

fixture, prefix, root = (Path(arg).resolve() for arg in sys.argv[1:4])
mode = sys.argv[4]
for arm, counts in (("split", "counts [4500, 3900, 2900, 2900]"),
                    ("swap", "counts [20000, 20000, 20000, 20000]")):
    fault = root / ("fault-prefix-" + arm)
    shutil.copytree(prefix, fault)
    p = fault / "include/cuda-emulator/fp32_pairs.h"
    text = p.read_text()
    for mode in ("rn", "rz", "rd", "ru"):
        fused = [f"fma<F32, {mode}>(x.{lane}, y.{lane}, z.{lane})" for lane in ("x", "y")]
        control = (fused[::-1] if arm == "swap" else
                   [f"add<F32, {mode}>(mul<F32, {mode}>(x.{lane}, y.{lane}), z.{lane})"
                    for lane in ("x", "y")])
        old, new = ("{" + ", ".join(pair) + "}" for pair in (fused, control))
        assert text.count(old) == 1
        text = text.replace(old, new)
    p.write_text(text)
    build = root / ("fault-build-" + arm)
    sp.run(["cmake", "-G", "Unix Makefiles", "-S", fixture, "-B", build,
            f"-DCMAKE_PREFIX_PATH={fault}", f"-DCMAKE_BUILD_TYPE={mode}",
            "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF", "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF"], check=True, stdout=sp.DEVNULL)
    sp.run(["cmake", "--build", build], check=True, stdout=sp.DEVNULL)
    obj = build / "CMakeFiles/fp32_pair_fused_replay.dir"
    assert str(p) in (obj / "replay.cpp.o.d").read_text()
    assert str(fault / "lib") in (obj / "link.txt").read_text()
    r = sp.run(["ctest", "--test-dir", build, "-R", "^fp32_pair_fused_fused$",
                "--output-on-failure", "--no-tests=error"], text=True, capture_output=True)
    (root / f"installed-{arm}.log").write_text(r.stdout)
    assert r.returncode == 8 and counts in r.stdout, r.stdout + r.stderr
    print(f"{arm} mutation: installed fused CTest rejected the output, {counts}", flush=True)
