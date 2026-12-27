# SPDX-License-Identifier: Apache-2.0
"""Run only the four counted MXFP4 decode probes of prototypes/bench/bench.cu."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ADAPTER = ROOT / "adapters/sparkplug"
ORACLE = runpy.run_path(str(HERE / "oracle.py"))
sha = ORACLE["digest"]
HEAD = "daa208b9142bcdd594e85aae89a371ba24d63e94"
CRATE = "crates/sparkplug-cuda/"
P1 = "prototypes/p1_mxf4/"
BENCH = "prototypes/bench/bench.cu"
INPUTS = ["include/sparkplug_cuda.h", "shim/rt_internal.h", "kernels/common.cuh", "kernels/spk_l2hint.cuh",
          P1 + "probe.cuh", P1 + "mxf4.cuh", P1 + "p1_experts.cu"]
GRIDS = {"W1": [(4096, 768, 0, 256, 32)] * 2, "W2": [(768, 4096, 0, 48, 32)] * 2,
         **{f"D{d}": [(256, 768, d, 768, 256)] + [(256, 768, d, 32, 32)] * 2 for d in (4, 3)}}


def need(ok, what):
    if not ok:
        raise SystemExit(f"FAIL {what}")


def pins():
    manifest = {k: v for v, k in (x.split() for x in (ADAPTER / "source.sha256").read_text().splitlines())}
    return {**{k: manifest[CRATE + k] for k in INPUTS},
            BENCH: "61adaa8223c592a71f3dcbfece156f8617971c8d6b7e3ad347b32f252680f552"}


def stage(repo, out):
    for name, digest in pins().items():
        data = subprocess.check_output(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob",
                                        HEAD + ":" + CRATE + name], timeout=15)
        need(sha(data) == digest, name)
        file = out / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    for name, file, first, last in [(BENCH, "mix.inc", 79, 84), (P1 + "p1_experts.cu", "digits.inc", 65, 105)]:
        data = b"".join((out / name).read_bytes().splitlines(keepends=True)[first-1:last])
        (out / file).write_bytes(data)
        print(file, first, last, sha(data), flush=True)


def build(out):
    includes = [ADAPTER, ROOT / "emu", ROOT / "emu/include", out, out / "kernels", out / "include", out / P1]
    objects, used = [], set()
    for path in [HERE / "probe.cpp", ROOT / "emu/cuda_emu.cpp"]:
        obj, dep = out / (path.stem + ".o"), out / (path.stem + ".d")
        subprocess.run(["g++", "-std=c++17", "-O2", "-U_FORTIFY_SOURCE", "-fno-strict-aliasing", "-fno-extern-tls-init", "-ffp-contract=off",
                        "-Wno-attributes", *[f"-I{p}" for p in includes], "-MD", "-MF", dep, "-c", path, "-o", obj],
                       check=True, timeout=90)
        objects.append(obj)
        for word in dep.read_text().replace(chr(92) + chr(10), " ").split(":", 1)[1].split():
            p = Path(word).resolve()
            if p.is_relative_to(out):
                used.add(str(p.relative_to(out)))
            else:
                need(any(p.is_relative_to(d) for d in [HERE, ADAPTER, ROOT / "emu", "/usr/include", "/usr/lib/gcc"]), p)
    need(used == (set(INPUTS) - {P1 + "p1_experts.cu"}) | {"digits.inc", "mix.inc"}, sorted(used))
    exe = out / "decode"
    subprocess.run(["g++", *objects, "-o", exe], check=True, timeout=30)
    return exe


def main(repo):
    need(sys.byteorder == "little", "requires little endian")
    cases, predictions = ORACLE["predict"]()
    need(predictions == json.loads((HERE / "predictions.json").read_text()), "prediction drift")
    with tempfile.TemporaryDirectory(prefix="p1-decode-") as temp:
        out = Path(temp).resolve()
        stage(repo, out)
        exe = build(out)
        for bad in ["D2", "W3"]:
            run = subprocess.run([exe, bad], capture_output=True, timeout=5)
            need(run.returncode == 2 and not run.stdout and not run.stderr, "unexpected case accepted")
            print("refused", bad, run.returncode, flush=True)
        for name, (clean, fault) in cases.items():
            run = subprocess.run([exe, name], capture_output=True, timeout=60)
            need(run.returncode == 0, (name, run.returncode, run.stderr[:500]))
            grids = [tuple(map(int, row.split())) for row in run.stderr.splitlines()]
            need(grids == GRIDS[name], (name, grids))
            ref = ORACLE["tape"](clean)
            red = ORACLE["tape"](fault)
            need(len(run.stdout) == 2 * len(ref), "short or extra output")
            data, mutated = run.stdout[:len(ref)], run.stdout[len(ref):]
            need(data == ref and mutated == red, (name, sha(data), sha(mutated)))
            size = len(clean[-1])
            y, wrong = data[-128-size:-128], mutated[-128-size:-128]
            need(any(y) and y != wrong, "ineffective control")
            print(name, "exit", run.returncode, "grids", grids, "clean", sha(y), "fault", sha(wrong),
                  "tape", sha(run.stdout), "first wrong byte", predictions[name]["first_byte"], flush=True)
    print("PASS four full CPU probes, four faults rejected, two unsupported requests refused")


if __name__ == "__main__":
    need(len(sys.argv) == 2, "expected Sparkplug checkout")
    main(sys.argv[1])
