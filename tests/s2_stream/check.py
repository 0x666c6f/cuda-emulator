# SPDX-License-Identifier: Apache-2.0
"""The adapter's opt-in synchronous stream: python3 -IB check.py interface|s2 SPARKPLUG_ROOT NEW_BUILD_DIRECTORY
Its launches beside unchecked ones, without Sparkplug: python3 -IB check.py link"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1]
ORACLE = EMU / "tests/atomic_max/s2.py"
PINS = {
    "include/sparkplug_columns.h": "3ccf3e80f19d526fd062cd98e321bdeb0bc8a1bf1f6ec285ea5c5086fbecd0f4",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "include/sparkplug_s2.h": "f1360be8abd51c2419ee7e99c963ae4df7295b6372881622b9fbcb485415fad7",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/k08_s2.cu": "d3c2899e434786970a2ae1a4c06a1976f0f55d02200916343f4c347c6e8d9d2b",
    "kernels/k08_s2.cuh": "70619919fdf21a4d19cebfbb2a0f1a2521642ea71b10070fef78b817187a5081",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
FLAGS = ["g++", "-std=c++17", "-O2", "-Wno-attributes", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
         "-ffp-contract=off", "-I" + str(EMU / "adapters/sparkplug"), "-I" + str(EMU / "emu"), "-I" + str(EMU / "emu/include"),
         "-Ikernels", "-Ishim", "-Iinclude", "-I."]
OTHER = "a stream that is not the runtime's"
REFUSED = {
    "no_runtime": "a runtime call without a synchronous runtime",
    "second_runtime": "a second synchronous runtime on this thread",
    "inside_kernel": "a runtime call from inside a kernel",
    "fill_null_stream": OTHER,
    "launch_other_stream": OTHER,
    "side_lane": OTHER,
    "sync_other_stream": OTHER,
    "copy_other_stream": OTHER,
    "attribute": "a launch attribute on the synchronous stream",
    "early_read": "a blocking copy before the stream was synchronized",
    "fill_past_probe": "a copy or fill past the runtime's probe",
    "read_past_probe": "a copy or fill past the runtime's probe",
    "kernel_past_probe": "a kernel wrote past the runtime's probe",
    "read_kind": "a blocking copy that is not device to host",
    "copy_kind": "a pitched copy that is not device to device",
    "copy_shape": "a pitched copy of no valid shape",
    "copy_overlap": "a pitched copy onto its source",
}


def build(directory, source, name, *extra):
    units = [EMU / "adapters/sparkplug/runtime.cpp", EMU / "emu/cuda_emu.cpp"]
    subprocess.run(FLAGS + list(extra) + [str(HERE / source), *map(str, units), "-o", name], cwd=directory, check=True)


def run(directory, binary, mode, order="ascending", data=b""):
    env = dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order)
    return subprocess.run(["./" + binary, mode], cwd=directory, input=data, capture_output=True, env=env, timeout=30)


def passes(result, what):
    if result.returncode or result.stderr:
        sys.exit(f"{what}: exit {result.returncode} {result.stderr!r}")
    return result.stdout


def refuses(result, reason, what):
    if result.returncode != -signal.SIGABRT or not result.stderr.startswith(f"cuda_emu: {reason} (".encode()) or result.stdout:
        sys.exit(f"{what}: not refused as expected: {result.returncode} {result.stderr!r}")
    print("refused", what)


def link_orders(directory, *extra, **units):
    """Two objects launch one kernel type, one of them unchecked. Without inlining, the linker sees both launches."""
    units.update(core=EMU / "emu/cuda_emu.cpp", linked=HERE / "linked.cpp", plain=HERE / "plain.cpp")
    for level in ("-O0", "-O2"):
        for name, source in units.items():
            subprocess.run(FLAGS + [*extra, level, "-c", str(source), "-o", name + ".o"], cwd=directory, check=True)
        for first, second in (("plain", "linked"), ("linked", "plain")):
            what = f"{level} {first} first"
            rest = [name + ".o" for name in units if name not in (first, second)]
            subprocess.run(["g++", first + ".o", second + ".o", *rest, "-o", "linked"], cwd=directory, check=True)
            got = passes(run(directory, "linked", "values"), what)
            if got != b"calls 128 busy 1\n":
                sys.exit(f"{what}: the checked launch was not used: {got!r}")
            print(what, got.decode().strip())
            for mode in ("side_lane", "launch_other_stream", "early_read"):
                refuses(run(directory, "linked", mode), REFUSED[mode], f"{what} {mode}")


def interface(directory):
    build(directory, "interface.cpp", "interface")
    build(directory, "interface.cpp", "default", "-DDEFAULT_ADAPTER")
    print(passes(run(directory, "default", "-"), "default").decode().strip())
    orders = {o: passes(run(directory, "interface", "values", o), o).decode().split() for o in ("ascending", "descending", "seeded:17")}
    up = [str(i) for i in range(7)]
    if orders["ascending"] != up or orders["descending"] != up[::-1] or sorted(orders["seeded:17"]) != up or orders["seeded:17"] in (up, up[::-1]):
        sys.exit(f"the block order did not reach the launch: {orders}")
    for name, blocks in orders.items():
        print(name, *blocks)
    refuses(run(directory, "interface", "values", "sideways"), "invalid block order", "order sideways")
    if passes(run(directory, "interface", "error"), "error") != b"SPK_E_CUDA failing(): CUDA error\n":
        sys.exit("SPK_CUDA lost an error")
    for mode, reason in REFUSED.items():
        refuses(run(directory, "interface", mode), reason, mode)
    early = subprocess.run(FLAGS + ["-DSPARKPLUG_EMU_SYNC_STREAM", "-fsyntax-only", "-x", "c++", "-"], cwd=directory, capture_output=True,
                           input=b'#include "launch_ex.h"\n#include <cuda_emu.h>\n')
    if early.returncode == 0 or b"its launches would not check the stream" not in early.stderr:
        sys.exit("launch_ex.h before the adapter was not refused")
    print("refused launch_ex.h before the adapter")
    link_orders(directory, runtime=EMU / "adapters/sparkplug/runtime.cpp")


def s2(directory):
    spec = importlib.util.spec_from_file_location("oracle", ORACLE)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)

    # PackP, both kernels, has_shape and the whole launcher. The decode kernels between them are left out.
    lines = (directory / "kernels/k08_s2.cu").read_bytes().splitlines(keepends=True)
    shape = [line for line in lines if line.startswith(b"bool has_shape(")]
    first = lines.index(b"struct PackP {\n")
    last = next(i for i, line in enumerate(lines) if line.startswith(b"/* ---- launchers"))
    entry = next(i for i, line in enumerate(lines) if line.startswith(b'extern "C" SpkStatus spk_rt_s2_pack('))
    if len(shape) != 1:
        sys.exit("ambiguous source")
    launcher = b"".join(lines[entry:])
    head = b"namespace {\nusing namespace s2;\n" + b"".join(lines[first:last]) + shape[0] + b"}  // namespace\n"
    (directory / "pack.inc").write_bytes(head + launcher)
    build(directory, "s2.cpp", "s2")

    plane, record = oracle.PLANE, oracle.RECORD
    for middle in (1674, 1675):
        data, image = oracle.fixture(middle)
        usable = middle == 1674
        installed = bytearray(data)
        for e in range(3):
            installed[e * record + 1572864:e * record + 1572864 + plane] = image[e * plane:(e + 1) * plane]
        stats = struct.pack("<i6I", 0, 3, middle + 4, 6, middle, 0 if usable else 24, usable)
        for mode in ("install", "keep"):
            want = stats + image + (installed if usable and mode == "install" else data)
            for order in ("ascending", "descending", "seeded:17"):
                got = passes(run(directory, "s2", mode, order, data), f"{middle} {mode} {order}")
                if got != want:
                    at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                    sys.exit(f"{middle} {mode} {order}: first difference at byte {at}, {got[:28].hex()}")
                print(middle, mode, order, "usable" if usable else "unusable", len(got), sha256(got).hexdigest())

    data, _ = oracle.fixture(1674)
    untouched = b"\xa9" * 24 + b"\xa5" * (3 * plane) + data
    for mode, status, text in (("capture", 5, b"packing scales during a graph capture\n"),
                               ("offset", 4, b"spk_rt_s2_pack: experts and image must be line-aligned\n")):
        got = run(directory, "s2", mode, data=data)
        if (got.returncode, got.stderr, got.stdout) != (0, text, struct.pack("<i", status) + untouched):
            sys.exit(f"{mode}: {got.returncode} {got.stderr!r}")
        print("status", status, mode, "nothing written")
    refuses(run(directory, "s2", "side", data=data), OTHER, "s2 side lane")
    refuses(run(directory, "s2", "null_stream", data=data), OTHER, "s2 null stream")

    # Faults in a private copy of the launcher.
    fence, stream = b"  SPK_CUDA(rt, cudaStreamSynchronize(rt->stream));\n", b"kPlane, rt->stream"
    for name, old, new, reason in (
        ("no_first_fence", fence, b"", "a blocking copy before the stream was synchronized"),
        ("no_last_fence", b"  " + fence, b"", "a return before the last fence"),
        ("fill_on_side", stream, b"kPlane, rt->side", OTHER),
        ("no_probe", b"(uint32_t*)rt->probe_out", b"nullptr", "an empty copy or fill"),
        ("probe_plus_4", b"(uint32_t*)rt->probe_out", b"(uint32_t*)rt->probe_out + 1", "a copy or fill past the runtime's probe"),
    ):
        changed = launcher.replace(b"\n" + old, b"\n" + new, 1) if old == fence else launcher.replace(old, new, 1)
        if changed == launcher:
            sys.exit("no such text: " + name)
        (directory / "pack.inc").write_bytes(head + changed)
        build(directory, "s2.cpp", name)
        refuses(run(directory, name, "install", data=data), reason, name)


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.argv[1:] == ["link"]:
        with tempfile.TemporaryDirectory() as directory:
            link_orders(directory, "-I" + str(HERE / "stand_in"))
        print("PASS link")
        return
    if len(sys.argv) != 4 or sys.argv[1] not in ("interface", "s2"):
        sys.exit(__doc__)
    if sys.byteorder != "little":
        sys.exit("requires little endian")
    root, directory = (Path(p).resolve() for p in sys.argv[2:])
    directory.mkdir()
    for name, digest in PINS.items():
        raw = (root / "crates/sparkplug-cuda" / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            sys.exit("source mismatch: " + name)
        (directory / name).parent.mkdir(exist_ok=True)
        (directory / name).write_bytes(raw)
    globals()[sys.argv[1]](directory)
    print("PASS", sys.argv[1])


if __name__ == "__main__":
    main()
