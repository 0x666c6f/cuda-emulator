# SPDX-License-Identifier: Apache-2.0
"""Manual CPU check for the signed K03 batch binding. See README.md."""
import hashlib
import json
from pathlib import Path
import re
import resource
import runpy
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "k03_batch_prefetch/check.py"))
O = runpy.run_path(str(HERE / "oracle.py"))
ROOT, CRATE = BASE["ROOT"], BASE["CRATE"]
need, tool = BASE["need"], BASE["tool"]
TARGET = f"{CRATE}/kernels/k03_batch.cu"
STRIDE = O["RECORD"].size
TRACE = O["TRACE"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def changes(ref, got, step):
    need(len(ref) == len(got), "wrong byte count")
    pairs = [(i, u[0], v[0]) for i, (u, v) in enumerate(zip(struct.iter_unpack("<I", ref), struct.iter_unpack("<I", got)))
             if u != v and i % 14 in step]
    return [len(pairs), list(pairs[0]) if pairs else None]


def summary(clean, values):
    return dict(sha256=list(map(sha, values)),
                ABC=changes(clean[0], values[0], range(10)), D=changes(clean[0], values[0], range(10, 14)),
                parts=changes(clean[1], values[1], range(14)), y=changes(clean[2], values[2], range(14)))


def stage(source, fault):
    text = BASE["lower"](source)
    original = BASE["BIND"]
    need(text.count(original) == 1, "unexpected s8 binding")
    expr = original
    if "A" in fault:
        expr = "  const uint32_t alt[4]={a[2],a[3],a[0],a[1]};" + expr.replace("(d, a,", "(d, alt,")
    if "B" in fault:
        expr = expr.replace("b0, b1", "b1, b0")
    if fault == "C":
        expr = expr.replace("c_lo, c_hi", "c_hi, c_lo")
    return text.replace(original, expr).encode()


def predict():
    inputs = O["inputs"]()
    cases = {f: O["expected"](f) for f in O["FAULTS"]}
    predictions = {f: summary(cases["clean"], val) for f, val in cases.items()}
    for f in ("A", "B", "C", "AB"):
        need(predictions[f]["ABC"][0] > 0, f + " must change operands")
        for field in ("D", "parts", "y"):
            need((predictions[f][field][0] == 0) == (f == "AB"), f + " wrong sensitivity " + field)
    return inputs, cases, dict(initial=sha(inputs), predictions=predictions,
                               checked="SIGABRT write 197/read 209, valid partial trace, no parts or y")


def build(out, src, checked):
    crate = src / CRATE
    include = [f"-I{p}" for p in (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include",
                                  crate / "kernels", crate / "include", crate / "shim")]
    kernel = ROOT / "tests/k03_primitives/kernel.cpp"

    def obj(name, path, *flags):
        if checked and name not in ("emu", "races"):
            flags += (("-DSPARKPLUG_EMU_NO_KERNEL",) if name == "probe" else
                      ("-DSPARKPLUG_EMU_SHARED_RACES", "-fsanitize=thread", "-fno-lto",
                       "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"))
        dest = out / (name + ".o")
        tool("g++", *BASE["FLAGS"], *include, *flags, "-MD", "-MF", dest.with_suffix(".d"), "-c", path, "-o", dest)
        return dest

    rest = [obj("linear", kernel, '-DSOURCE="k03_linear.cu"', "-DREGION=linear_region"),
            obj("fp8", kernel, "-DFP8", '-DSOURCE="k04_fp8.cu"', "-DREGION=fp8_region"),
            obj("runtime", ROOT / "adapters/sparkplug/runtime.cpp"), obj("emu", ROOT / "emu/cuda_emu.cpp"),
            obj("probe", HERE / "probe.cpp")]
    if checked:
        rest.append(obj("races", ROOT / "emu/shared_races.cpp"))

    def program(label, data):
        (src / TARGET).write_bytes(data)
        batch = obj(label + "_batch", kernel, "-DBATCH", "-include", "prefetch_l2.h", "-include", HERE / "trace.h",
                    '-DSOURCE="k03_batch.cu"', "-DREGION=batch_region")
        exe = out / label
        tool("g++", "-no-pie", "-Wl,--no-undefined", batch, *rest, "-o", exe)
        BASE["closure"]([f.with_suffix(".d") for f in [batch, *rest]], src, {**BASE["SOURCES"], TARGET: sha(data)})
        need(("emu::races_launch()" in tool("nm", "-C", "--defined-only", exe)) == checked, "wrong race mode")
        return exe

    return program


def check_run(exe, inputs, wanted, checked):
    tape = exe.with_suffix(".bin")
    tape.write_bytes(inputs)
    proc = subprocess.run([exe, tape], timeout=30, capture_output=True)
    data = tape.read_bytes()
    print(exe.name, "exit", proc.returncode, "tape", sha(data), proc.stderr.decode().strip(), flush=True)
    need(not proc.stdout and len(data) == len(inputs), "unexpected output")
    trace, parts, y = wanted
    if checked:
        need(proc.returncode == -signal.SIGABRT and data[:-TRACE] == inputs[:-TRACE], "expected abort before stores")
        msg = proc.stderr.decode()
        need(msg.startswith("cuda_emu: a data race in shared memory at byte "), "wrong stop")
        sites = re.findall(r"(read|write) \(code (0x[0-9a-f]+)\)", msg)
        need(len(sites) == 2, "wrong access count")
        frames = tool("addr2line", "-e", exe, sites[0][1], sites[1][1])
        lines = re.findall(r"/k03_batch\.cu:(\d+)", frames)
        need(len(lines) == 2 and dict(zip([x[0] for x in sites], lines)) == {"read": "209", "write": "197"}, frames)
        changed = 0
        for start in range(len(data) - TRACE, len(data), STRIDE):
            loc = slice(start, start + STRIDE)
            if data[loc] != inputs[loc]:
                offset = start - len(data) + TRACE
                need(data[loc] == trace[offset:offset+STRIDE], "wrong partial record")
                changed += 1
        need(96 <= changed < TRACE // STRIDE, "missing or excessive race progress")
        print("checked: read 209, write 197, exact completed records", changed, flush=True)
        return
    need(proc.returncode == 0 and not proc.stderr, "ordinary process failed")
    ref = bytearray(inputs)
    end = len(ref) - TRACE
    ypos = end - len(O["GUARD"]) - len(y)
    ppos = ypos - len(O["GUARD"]) - 32 * 16 * 2304 * 4
    ref[ppos:ppos+len(parts)] = parts
    ref[ypos:ypos+len(y)] = y
    ref[end:] = trace
    if ref != data:
        i = next(i for i, (a, b) in enumerate(zip(ref, data)) if a != b)
        raise BASE["Wrong"](f"{exe.name} byte {i}: expected {ref[i]}, got {data[i]}")
    print("exact", exe.name, json.dumps(summary(wanted, (data[end:], data[ppos:ppos+len(parts)], data[ypos:ypos+len(y)]))["sha256"]), flush=True)


def main(arg):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    need(sys.byteorder == "little", "little endian required")
    inputs, cases, frozen = predict()
    if arg == "--predict":
        print(json.dumps(frozen, indent=2))
        return
    need(sha(json.dumps(frozen, sort_keys=True).encode()) == "854590544c5259f31ae0a6c1e8b989aa7034d0fc3d98c9a4a683efd5e4df5e2c", "oracle drift")
    print(json.dumps(frozen, sort_keys=True), flush=True)
    with tempfile.TemporaryDirectory(prefix="fingerprint-") as temp:
        out = Path(temp).resolve()
        src = out / "sparkplug"
        for name, digest in BASE["SOURCES"].items():
            data = subprocess.check_output(["git", "--no-replace-objects", "-C", arg, "cat-file", "blob",
                                            BASE["COMMIT"] + ":" + name], timeout=30)
            need(sha(data) == digest, name)
            (src / name).parent.mkdir(exist_ok=True, parents=True)
            (src / name).write_bytes(data)
        source = (src / TARGET).read_text()
        staged = {f: stage(source, f) for f in cases}
        need(len(set(staged.values())) == len(cases), "ineffective mutation")
        print("staged", {f: sha(v) for f, v in staged.items()}, flush=True)
        for checked in [False, True]:
            dest = out / ("instrumented" if checked else "ordinary")
            dest.mkdir()
            program = build(dest, src, checked)
            for f in (["clean"] if checked else cases):
                exe = program("checked" if checked else f, staged[f])
                check_run(exe, inputs, cases[f], checked)
    print("PASS ordinary binding, four rejected mutations, separate expected race stop")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("expected Sparkplug checkout or --predict")
    main(sys.argv[1])
