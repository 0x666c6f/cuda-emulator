# SPDX-License-Identifier: Apache-2.0
"""Manual CPU-only whole-file K05 gate, selection and grouping check."""
import hashlib
from pathlib import Path
import resource
import shlex
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = {
    "kernels/k05_router.cu": "ae81ca015cea98ce4dcc8daea60fa83da571d5a174f061c7f4e94d4e439d5925",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
}
E, K = 37, 4
# rows, width, entry length, selected commit row (None for all), pruning, launch trace
CASES = (
    (4, 35, 0, 2, True, (1, 0, 0, 0, 1, 0, 0)),
    (3, 35, 0, None, False, (0, 1, 0, 0, 1, 0, 0)),
    (8, 35, 2, None, True, (0, 0, 1, 0, 1, 0, 0)),
    (11, 35, 0, None, True, (0, 1, 1, 0, 1, 1, 1)),
    (33, 264, 3, None, True, (0, 0, 0, 1, 1, 1, 0)),
    (33, 264, 11, None, True, (0, 0, 0, 1, 1, 1, 0)),
    (1, 16, 0, None, False, None),
)
SEEDS = (1, 17, 103)
GUARD = b"\xa5" * 128


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bf16(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def put(array, index, value, fmt="I"):
    struct.pack_into("<" + fmt, array, 4 * index, value)


def oracle(case, lose_tail=False):
    rows, d, entry, commit, prune, trace = CASES[case]
    gate = [[32 * int((3 * e + j) % 13 < 2) for j in range(d - 1)] +
            [32 * int(e % 11 == 0 and not lose_tail)] for e in range(E)]
    x = [[int(j == (5 * r + 1) % (d - 1) or j == d - 1) for j in range(d)] for r in range(rows)]
    bias = [0.625 if e == 36 else 0.125 if e in (30, 33) else 0 for e in range(E)]
    inputs = (b"".join(map(bf16, gate)) + bytes((40 - E) * d * 2) +
              b"".join(map(bf16, x)) + struct.pack(f"<{E}f", *bias))
    if trace is None:
        return inputs, {}
    cap = rows * K
    slots = 32 * E + cap
    limit = E + (cap + 15) // 16
    token = 1 + 2 * limit
    slot = token + slots
    weight = slot + slots
    logits, ids, weights, groups = [bytearray(b"\xa5" * (4 * n))
                                     for n in (rows * E, cap, cap, weight + slots)]
    controls = bytearray(b"\xa5" * (11 * 512))
    counts = [7 + i for i in range(11)]
    for i in range(11):
        struct.pack_into("<I", controls, i * 512 + 328, commit or 0)
    by_expert = [[] for _ in range(E)]
    for r in range(rows) if commit is None else [commit]:
        # Integer dot products are exact in any reduction order. Float32 sigmoid
        # at 0 is 1/2, and at 32 or 64 the denominator rounds to 1.
        scores = [sum(a * b for a, b in zip(row, x[r])) for row in gate]
        for e, value in enumerate(scores):
            put(logits, r * E + e, value, "f")
        mass = [2 if v else 1 for v in scores]  # twice the unbiased weight
        top = sorted(range(E), key=lambda e: (-(mass[e] / 2 + bias[e]), e))[:K]
        order = sorted(top, key=lambda e: (-mass[e], e))
        total = sum(mass[e] for e in top)
        kept = set()
        before = 0
        for e in order:
            if not prune or 2 * before < total:
                kept.add(e)
            before += mass[e]
        counts[r // entry if entry else 0] += len(kept)
        norm = sum(mass[e] for e in kept)
        for j, e in enumerate(top):
            value = 2 * mass[e] / norm if e in kept else 0
            put(ids, K * r + j, e if e in kept else -1, "i")
            put(weights, K * r + j, value, "f")
            if e in kept:
                by_expert[e].append((r, j, value))

    for i, count in enumerate(counts):
        struct.pack_into("<I", controls, i * 512 + 376, count)
    size = pos = 0
    for e, hits in enumerate(by_expert):
        if rows > 8:
            put(groups, weight + cap + e, len(hits))
        if hits:
            put(groups, 1 + size, e)
            put(groups, 1 + limit + size, len(hits))
            size += 1
        for r, j, value in hits:
            put(groups, token + pos, r)
            put(groups, slot + pos, j)
            put(groups, weight + pos, value, "f")
            pos += 1
    put(groups, 0, size)
    fields = {"trace": struct.pack("<7I", *trace)}
    for name, data in zip(("logits", "ids", "weights", "groups"), (logits, ids, weights, groups)):
        fields[name] = GUARD + data + GUARD
    fields["controls"] = GUARD * 4 + controls + GUARD * 4
    fields["inputs"] = inputs
    return inputs, fields


def mismatch(expected, actual):
    at = 0
    for name, want in expected.items():
        got = actual[at:at + len(want)]
        need(len(got) == len(want), "short " + name)
        if got != want:
            i = next(i for i, v in enumerate(want) if got[i] != v)
            return name, i, want[i], got[i]
        at += len(want)
    need(at == len(actual), "trailing bytes")
    return None


class WideDecodeUnsupported(ValueError):
    pass


def needs_inline_load(rows, d, entry, commit):
    # adapter.cpp requires aligned gate and x, always supplies ctl, never logits_in.
    # k05_router.cu:150,515-535: only the batched gate avoids the load at :110.
    selected = 1 if commit is not None else rows
    batch = selected > 8 and entry != 0 and 8 * d * 2 <= 48 * 1024
    return d % 8 == 0 and not batch


def run(exe, case, seed, inputs):
    need(type(case) is int and 0 <= case < len(CASES), "unknown K05 case")
    if needs_inline_load(*CASES[case][:4]):
        raise WideDecodeUnsupported("K05 wide decode requires ld.global.u32")
    return subprocess.run([exe, str(case), str(seed)], input=inputs, capture_output=True, timeout=15)


def wide_refusal(source):
    # Bind the actual dispatch, alignment check and case table before any build.
    kernel = "kernels/k05_router.cu"
    need(sha((source / "crates/sparkplug-cuda" / kernel).read_bytes()) == PINS[kernel], "changed K05")
    adapter = (HERE / "adapter.cpp").read_bytes()
    need(sha(adapter) == "b64464f3c78b1c86a0afd1677dddcd7c8ebca0947239c69ceeb6c33c0ef079b0",
         "changed K05 adapter, recheck dispatch")
    table = adapter.split(b"constexpr Shape cases[] = {", 1)[1].split(b"};", 1)[0]
    wanted = ",".join("{%d,%d,%d,%d,%d}" % (r, d, n, c or 0, prune)
                      for r, d, n, c, prune, _ in CASES)
    need(b"".join(table.split()) == wanted.encode(), "K05 shape table drift")
    need(CASES[6][:4] == (1, 16, 0, None), "missing wide control")
    # At exactly 48 KiB the batched path is legal. One extra word forces fallback.
    for args, refuse in (((9, 3072, 3, None), False), ((9, 3080, 3, None), True),
                         ((8, 16, 2, None), True), ((9, 16, 0, None), True),
                         ((9, 16, 0, 2), True), ((1, 35, 0, None), False)):
        need(needs_inline_load(*args) == refuse, ("K05 dispatch boundary", args))

    # A missing guard must fail this assertion even if a child would have aborted.
    # Neither the real call nor the seeded bypass can reach a process.
    inputs, _ = oracle(6)
    with patch.object(subprocess, "run", return_value=None) as boundary:
        try:
            run("k05-never-execute", 6, 1, inputs)
        except WideDecodeUnsupported as err:
            need(str(err) == "K05 wide decode requires ld.global.u32", str(err))
        else:
            raise AssertionError("wide decode admitted")
        boundary.assert_not_called()
        with patch.dict(run.__globals__, needs_inline_load=lambda *_: False):
            run("k05-never-execute", 6, 1, inputs)
        boundary.assert_called_once_with(["k05-never-execute", "6", "1"],
                                         input=inputs, capture_output=True, timeout=15)
    print("REFUSED K05 wide decode before spawn, bypass caught at mock boundary")


def exercise(exe):
    clean = [oracle(i) for i in range(5)]
    for case, (inputs, expected) in enumerate(clean):
        for seed in SEEDS:
            result = run(exe, case, seed, inputs)
            need(result.returncode == 0 and not result.stderr, (case, seed, result.stderr))
            diff = mismatch(expected, result.stdout)
            need(diff is None, (case, seed, diff))
        print("PASS", case, "seeds", SEEDS, "bytes", len(result.stdout), "sha256", sha(result.stdout))

    # The first wrong output is specified independently of the corrupted input echo.
    for name, case, tail, first in (
        ("lost last gate column", 4, True, ("logits", 128 + 2, 128, 0)),
        ("wrong entry length", 5, False, ("controls", 512 + 376, 13, 29)),
    ):
        inputs, bad = oracle(case, tail)
        result = run(exe, case, SEEDS[0], inputs)
        need(result.returncode == 0 and not result.stderr, (name, result.stderr))
        need(mismatch(bad, result.stdout) is None, name + " unexpected collateral change")
        diff = mismatch(clean[4][1], result.stdout)
        need(diff == first, (name, diff))
        print("REJECT", name, diff)


def main(source):
    need(sys.byteorder == "little", "requires little endian")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cuda = source / "crates/sparkplug-cuda"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        # Bind just this family and its four direct/transitive public inputs.
        for path, digest in PINS.items():
            data = (cuda / path).read_bytes()
            need(sha(data) == digest, "changed input " + path)
            dst = folder / path
            dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(data)
        exe = folder / "k05"
        includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include",
                    folder / "kernels", folder / "shim", folder / "include"]
        cmd = ["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
               "-fno-extern-tls-init", "-ffp-contract=off", "-DSPK_L2_HINTS=0",
               *(f"-I{x}" for x in includes), HERE / "adapter.cpp", ROOT / "adapters/sparkplug/runtime.cpp",
               ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp", "-o", exe]
        print(shlex.join(map(str, cmd)), flush=True)
        subprocess.run(cmd, check=True, timeout=90)
        print("binary sha256", sha(exe.read_bytes()), flush=True)
        exercise(exe)


if __name__ == "__main__":
    only = sys.argv[1:2] == ["--wide-refusal-only"]
    if len(sys.argv) != 2 + int(only):
        sys.exit("usage: check.py [--wide-refusal-only] SPARKPLUG_ROOT")
    source = Path(sys.argv[-1]).resolve(strict=True)
    wide_refusal(source)
    if not only:
        main(source)
