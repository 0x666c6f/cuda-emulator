# SPDX-License-Identifier: Apache-2.0
"""Manual CPU source fixture for the named consumer selector vision::cells_as_rows."""
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
TREE = "f688c6de6ebe4e64ac78c69d02832eeffecf7f20"
PINS = {
    "tests/vision.rs": "9b0108b58b6990e126a8aa4bc2f1c5dfd54b73dcc68a022c8ccac83de8309ae2",
    "src/vision.rs": "1d3b958e3feef2aa0d7e07dbf54ef6af6176fe0e864f2921bebd9870cf30a847",
    "src/vision/reference.rs": "fcba7132fac070fb61a155633d80738244e5b8a9ce65354e407ab1d382f2174f",
    "kernels/vision.cu": "ec2ee74dc129c488348d184e8b7d2fdf7cf738c8b1cb70d2d1e0f0bd10f9407d",
    "include/sparkplug_vision.h": "8aa7636ec0b905713d35e43e387d84de01374f6c934689d5374bef49fc928133",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
}
CASES = (
    (1, 1, 14, 3, 592, 0), (22, 34, 14, 3, 592, 0), (3, 5, 4, 3, 48, 0),
    (11, 17, 2, 256, 1024, 1), (55, 1, 2, 32, 128, 1),
)
GUARD = struct.pack("<f", 12345.5)
LINE = GUARD * 32
MASK = (1 << 64) - 1
SEEDS = (1, 17, 103)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(source, folder):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", source, *args], timeout=15)

    require(git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines() == [COMMIT, TREE], "consumer pin")
    for path, digest in PINS.items():
        data = git("show", COMMIT + ":crates/sparkplug-cuda/" + path)
        require(sha(data) == digest, "source drift: " + path)
        dest = folder / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    lines = (folder / "kernels/vision.cu").read_bytes().splitlines(keepends=True)
    # Pinned include pair, namespace, complete kernel and host launcher. No CUDA rewrites.
    ranges = ((14, 17), (369, 384), (389, 389), (437, 447))
    body = b"".join(b"".join(lines[lo - 1:hi]) for lo, hi in ranges)
    print("SOURCE", COMMIT, "vision::cells_as_rows", sha(body), flush=True)
    return body


def noise(n):
    # tests/vision.rs:17-26. The high 24 bits and their binary scaling are exact.
    state = ((6 * 0x9E3779B97F4A7C15) & MASK) | 1
    data = bytearray(4 * n)
    for i in range(n):
        state ^= (state << 13) & MASK
        state ^= state >> 7
        state ^= (state << 17) & MASK
        struct.pack_into("<f", data, 4 * i, (state >> 40) / 8388608.0 - 1.0)
    return bytes(data)


def oracle(shape, x):
    # Walk the source image in coordinate order, scattering each word to its cell.
    rows, cols, side, channels, stride, interleaved = shape
    height, width = rows * side, cols * side
    y = bytearray(rows * cols * stride * 4)
    words = memoryview(x).cast("I")
    dest = memoryview(y).cast("I")
    for row in range(height):
        cell_row, dr = divmod(row, side)
        for col in range(width):
            cell_col, dc = divmod(col, side)
            start = (cell_row * cols + cell_col) * stride + dr * side + dc
            pixel = row * width + col
            for channel in range(channels):
                src = pixel * channels + channel if interleaved else channel * height * width + pixel
                dest[start + channel * side * side] = words[src]
    return bytes(y)


def invoke(exe, mode, packet=b"", status=0):
    p = subprocess.run([exe, mode], input=packet, capture_output=True, timeout=30)
    require(p.returncode == status and not p.stderr, (mode, p.returncode, p.stderr[:500]))
    return p.stdout


def main(source, tmp):
    require(sys.byteorder == "little" and struct.calcsize("I") == 4, "requires little-endian uint32")
    body = stage(source, tmp)
    flags = ["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
             "-fno-extern-tls-init", "-ffp-contract=off", "-DSPK_L2_HINTS=0",
             "-Iadapters/sparkplug", "-Iemu", "-Iemu/include", "-I" + str(tmp),
             "-I" + str(tmp / "kernels"), "-I" + str(tmp / "include")]

    def build(args):
        cmd = flags + list(map(str, args))
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, timeout=60, check=True)

    objects = []
    for path in ("adapters/sparkplug/runtime.cpp", "emu/api.cpp", "emu/cuda_emu.cpp"):
        obj = tmp / (Path(path).stem + ".o")
        build(["-c", path, "-o", obj])
        objects.append(obj)

    def binary(label, data):
        (tmp / "unfold.inc").write_bytes(data)
        exe = tmp / label
        build([HERE / "launch.cpp", *objects, "-o", exe])
        print("BUILD", label, sha(data), sha(exe.read_bytes()), flush=True)
        return exe

    exe = binary("clean", body)
    report = invoke(exe, "refuse")
    require(report == b"7 invalid calls, 0 attempts, 0 grids, unchanged buffers\n", report)
    print("REFUSED", report.decode().strip())
    cases = []
    for index, shape in enumerate(CASES):
        rows, cols, side, channels, stride, _ = shape
        x = noise(rows * cols * side * side * channels)
        y = oracle(shape, x)
        parent = LINE + x + LINE
        initial = GUARD * (rows * cols * stride + 64)
        packet = parent + initial
        expected = parent + LINE + y + LINE
        cases.append((x, packet, expected))
        for seed in SEEDS:
            header = struct.pack("<7I", *shape, seed)
            if index == 0 and seed == SEEDS[0]:
                for bad in (packet[:-1], packet + b"x"):
                    require(not invoke(exe, "run", header + bad, 2), "bad frame wrote output")
                print("REFUSED short and trailing frame")
            actual = invoke(exe, "run", header + packet)
            require(actual == expected, ("guard or output mismatch", index, seed, sha(actual), sha(expected)))
        print("MATCH", json.dumps(dict(case=index, shape=shape, seeds=SEEDS, input_sha256=sha(x),
                                       output_sha256=sha(y), words=len(y) // 4, guarded_sha256=sha(actual),
                                       padding_words=(stride - channels * side * side) * rows * cols)), flush=True)

    # Real mutations of temporary source only. Demand the entire predicted corruption.
    mutants = [
        ("layout", 3, b"v = a.interleaved ?", b"v = false ?", 1),
        ("padding", 0, b"a.y[i] = v;", b"if (c < a.channels) a.y[i] = v;", 588),
        ("tail", 0, b"if (i >=", b"if (i >", 592),
    ]
    for label, index, old, new, first in mutants:
        require(body.count(old) == 1, label)
        faulty = binary(label, body.replace(old, new))
        shape = CASES[index]
        x, packet, expected = cases[index]
        start = len(x) + 3 * len(LINE)
        predicted = bytearray(expected)
        if label == "layout":
            predicted[start:-len(LINE)] = oracle((*shape[:-1], 0), x)
        elif label == "padding":
            predicted[start + 588 * 4:start + 592 * 4] = GUARD * 4
        else:
            # i=592 is cell 1, channel 0, (dr,dc)=(0,0). At row 14 the
            # planar address aliases the first word of the next plane.
            require(shape == (1, 1, 14, 3, 592, 0), "tail control must stay within both parents")
            predicted[start + 592 * 4:start + 593 * 4] = x[196 * 4:197 * 4]
        for seed in SEEDS:
            actual = invoke(faulty, "run", struct.pack("<7I", *shape, seed) + packet)
            require(actual == predicted and actual != expected, (label, seed, "unexpected fault extent"))
            diff = next(i for i, (a, b) in enumerate(zip(expected, actual)) if a != b)
            require((diff - start) // 4 == first, (label, seed, diff))
        print("REJECT", label, "first y word", first, "first byte", diff - start, "seeds", SEEDS,
              "guarded sha256", sha(actual), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_ROOT")
    with tempfile.TemporaryDirectory() as work:
        main(Path(sys.argv[1]).resolve(strict=True), Path(work))
