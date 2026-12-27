# SPDX-License-Identifier: Apache-2.0
"""K11 and K12 at the last row of a native window of 1,048,576 positions, through a shuffled page table, on the CPU.

    python3 tests/k11_native_window/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/k11_native_window/check.py --expected      the oracle's answer alone: nothing is built or launched

Exit 0: with 20 and with 48 SMs, with and without a table, everything is as the oracle said beforehand, and each of the two faults
leaves what it said for that fault. Exit 1: anything else. See README.md."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import expected as e  # beside this file; it puts tests/k12_smqa on the path
import check as k12check  # tests/k12_smqa: the pins, the build and the bound
from check import need

HERE = Path(__file__).resolve().parent
# The consumer's test, from which the inputs, the launches and the assertions here were copied: its path, blob and SHA-256.
TEST = ("crates/sparkplug-cuda/tests/paged.rs", "04041ab0d14c6da7db39ae07afeb38e89f66168c",
        "93e443104f3d3ead15bb0373ba2301ebcd9c7b68bccd3bf467dc6fb4f80f2de9")
# Of the inputs and of everything that has to match to the bit; of K12's outputs, whose exp is the C library's; and of the split
# K12's with the fault in the merge.
FROZEN = ("30f089c825fbf030340a14a02dd7d70d2569702785b17f79823bc06b6adef47c",
          "f07743acabbd375da33d872ba16917a6790808b6c1f2dbc5aa666616f88bd797",
          "a39a157d3a6755e169aa0843767cae745ebda1cd01537918df32e9f19e7cb10d")
# A page number that ends at 2,048 pages, the 524,288 positions that a slot could have before.
PAGE_NUMBER = "kernels/common.cuh", "t[pos >> SPK_KV_PAGE_SHIFT]", "t[(pos >> SPK_KV_PAGE_SHIFT) & 2047u]"
# A merge that adds the partial sums of 32 blocks at most: all there are with 20 SMs, half of them with 48.
MERGE = "kernels/k11_dsa.cu", "b0 < nb; b0 += 16u", "b0 < nb && b0 < 32u; b0 += 16u"
FAULTS = {"page number": PAGE_NUMBER, "merge": MERGE}
RUNS = {"flat": ("flat", 1, e.PAGES), "shuffled": ("shuffled", 2, e.PAGES), "fault": ("shuffled", 2, e.PAGES // 2)}
# By the SMs of the runtime, GB10's 48 or the 20 of k12_smqa: the blocks of the two scans, and those that a row of the split K12
# is spread over, with the bytes of shared memory that its merge then takes.
SIZES = {20: (40, 20, 32, 320), 48: (96, 48, 64, 576)}
ROW = e.H * e.HD * 2  # bytes of a row of K12's output
OUTPUTS = "K12", "K12, split"
KV, KEY = 2 * e.HD + 16, e.ID + 4


def pinned_test(repo):
    path, blob, digest = TEST
    git = lambda *what: subprocess.run(["git", "--no-replace-objects", "-C", repo, *what], capture_output=True, timeout=30)
    read = git("cat-file", "blob", blob)
    need(read.returncode == 0 and hashlib.sha256(read.stdout).hexdigest() == digest, "the consumer's paged.rs, as pinned",
         f"the repository does not have the blob {blob}")
    if git("rev-parse", "--verify", f"HEAD:{path}").stdout.decode().strip() != blob:
        print("note HEAD of the repository has another paged.rs: compare its test with this fixture", flush=True)


def launches(sms):
    step, rows, blocks, shared = SIZES[sms]
    k12 = [("k_smqa_tc", 1, 1, 256, 26440), ("k_smqa_tc", 1, blocks, 256, 26440), ("k_smqa_merge", 1, 16, 256, shared)]
    return [("k_dsa_dots", 17, 1, 256, 6144), ("k_dsa_append", 1, 1, 256, 0), ("k_dsa_scan_step", step, 1, 256, 35856),
            ("k_dsa_select_step", 1, 1, 512, 42128), *k12,
            ("k_dsa_dots_rows", 17, 8, 256, 24576), ("k_dsa_append", 32, 1, 256, 0), ("k_dsa_scan_rows", rows, 1, 256, 100096),
            ("k_dsa_select", 32, 1, 512, 0), *k12, *k12]


def codes(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def answer(job):
    """The oracle for one run: the exact fields, and K12 in one launch and split as (value, the size its bound is relative to)."""
    inputs, rows, (layout, _, pages), upto = job
    script = e.Script(inputs, rows, layout, pages)
    whole = script.attention()
    return script.exact(), whole, whole if upto == e.TOPK else script.attention(upto)


def decode(data, width):
    """The probe's report by field. Every byte is accounted for."""
    at = 0

    def take(n):
        nonlocal at
        at += n
        if at > len(data):
            sys.exit("FAIL the report ends early")
        return data[at - n:at]

    def word():
        return struct.unpack("<I", take(4))[0]
    got = {name: take(8 * word()) for name in ("scores after the step", "scores after the pass")}
    got["guards and inputs"] = word()
    got["launches"] = []
    for _ in range(word()):
        name = take(word()).decode()
        got["launches"].append((name, word(), word(), word(), word()))
    for name in ("KV rows", "index keys"):
        got[name] = take(word() * (4 + width[name]))
    for name in ("head weights", "x_ln", "selection", *OUTPUTS):
        got[name] = take(word())
    if at != len(data):
        sys.exit("FAIL the report goes on")
    return got


def differ(want, got, sms, stats):
    """The fields that are not what the oracle said."""
    exact, *attention = want
    wrong = [name for name in exact if got[name] != exact[name]]
    wrong += ["launches"] * (got["launches"] != launches(sms)) + ["guards and inputs"] * (got["guards and inputs"] != 1)
    oracle = e.k12
    for name, values in zip(OUTPUTS, attention):
        seen = struct.unpack(f"<{3 * ROW // 2}H", got[name][:3 * ROW])
        ok = got[name][3 * ROW:] == bytes((e.ROWS - 3) * ROW)  # K12 does not run for the other rows
        for bits, (mean, size) in zip(seen, values):
            slack = k12check.TENSOR * size
            low, high = oracle.bf16(mean - slack), oracle.bf16(mean + slack)
            ok = ok and low <= oracle.bf16_value(bits) <= high
            stats["near a tie"] += low != high
            stats["other than the nearest"] += oracle.bf16_value(bits) != oracle.bf16(mean)
        wrong += [name] * (not ok)
    return wrong


def rel(got, want):
    """paged.rs rel()."""
    return math.sqrt(math.fsum((g - w) ** 2 for g, w in zip(got, want)) / math.fsum(w * w for w in want))


def consumer(got, want, table):
    """The assertions of the consumer's test that fail. It reads two rows of the pass and the step's."""
    exact, attention, _ = want
    three = [e.LAST, e.MIDDLE, e.MIDDLE + 1]

    def records(data, width, places):
        rows = {struct.unpack("<I", data[i:i + 4])[0]: data[i + 4:i + 4 + width] for i in range(0, len(data), 4 + width)}
        return [rows.get(p, b"\xA5" * width) for p in places]
    places = [table[p // e.PAGE] * e.PAGE + p % e.PAGE for p in three]
    failed = []
    for name, width in ("KV rows", KV), ("index keys", KEY):
        if records(got[name], width, places) != records(exact[name], width, three):
            failed.append(name)
    failed += [name for name, n in (("head weights", 3 * e.IH * 4), ("selection", 3 * e.TOPK * 4)) if got[name][:n] != exact[name][:n]]
    sel = struct.unpack(f"<{3 * e.TOPK}i", got["selection"][:3 * e.TOPK * 4])
    for i, position in enumerate(three):
        row = sel[i * e.TOPK:(i + 1) * e.TOPK]
        if not (all(a < b for a, b in zip(row, row[1:])) and row[0] >= 0 and position - 2 <= row[-1] <= position):
            failed.append(f"the order or the end of selection {i}")
    nearest = [e.k12.bf16(v) for v, _ in attention]
    far = [rel([e.k12.bf16_value(b) for b in struct.unpack(f"<{3 * ROW // 2}H", got[name][:3 * ROW])], nearest) for name in OUTPUTS]
    failed += [name for name, d in zip(OUTPUTS, far) if not d <= 1e-4]
    return failed, max(far)


def freeze(data, want):
    """The digests, and what the answers have to say themselves before anything is compared with them."""
    exact, outputs = hashlib.sha256(), hashlib.sha256()
    for name in RUNS:
        fields, attention, _ = want[name]
        exact.update(name.encode() + data[name])
        for field in sorted(fields):
            exact.update(field.encode() + struct.pack("<Q", len(fields[field])) + fields[field])
        outputs.update(name.encode() + codes(e.k12.bf16(v) for v, _ in attention))
    merged = hashlib.sha256(codes(e.k12.bf16(v) for v, _ in want["merge"][2]))
    digests = exact.hexdigest(), outputs.hexdigest(), merged.hexdigest()
    print("expected before any launch:", *digests, flush=True)
    flat, shuffled, fault = (want[name][0] for name in RUNS)
    logical = [name for name in flat if name not in ("KV rows", "index keys")]
    need(all(flat[n] == shuffled[n] for n in logical) and want["flat"][1] == want["shuffled"][1],
         "the oracle: a table moves records and nothing else")
    sel = struct.unpack(f"<{e.ROWS * e.TOPK}i", flat["selection"])
    row = [sel[r * e.TOPK:(r + 1) * e.TOPK] for r in range(3)]
    need(row[0] == tuple(range(e.LAST - e.TOPK, e.LAST)) and row[1][-1] == e.MIDDLE and row[2][-2:] == (e.MIDDLE, e.MIDDLE + 1),
         "the oracle: the last position scores below the ties before it; the rows at 524,287 and 524,288 select themselves")
    need(digests[0] == FROZEN[0], "the oracle: as frozen before the first launch")
    if digests[1:] != FROZEN[1:]:
        print("note K12's outputs are not those frozen: another C library may round exp differently", flush=True)
    far = rel([e.k12.bf16(v) for v, _ in want["merge"][2]], [e.k12.bf16(v) for v, _ in want["merge"][1]])
    need(far > 0.01, f"the oracle: with 48 SMs the wrong merge puts the split K12 {far:.2f} off, relative")
    return [name for name in flat if fault[name] != shuffled[name]]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if sys.argv[1] != "--expected":
        pinned_test(sys.argv[1])
    inputs = e.Inputs()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(e.stored, [inputs] * e.ROWS, range(e.ROWS), chunksize=4))
        jobs = [(inputs, rows, run, e.TOPK) for run in RUNS.values()] + [(inputs, rows, RUNS["shuffled"], 32 * 32)]
        want = dict(zip([*RUNS, "merge"], pool.map(answer, jobs)))
    data = {name: inputs.data(layout, seed) for name, (layout, seed, _) in RUNS.items()}
    moved = freeze(data, want)
    print("ok the oracle: the wrong page number changes", ", ".join(moved), flush=True)
    if sys.argv[1] == "--expected":
        return
    with tempfile.TemporaryDirectory(prefix="k11-native-") as temp, ThreadPoolExecutor(8) as pool:
        out = Path(temp)
        crates = {name: out / name / "crates/sparkplug-cuda" for name in ("good", *FAULTS)}
        for crate in crates.values():
            k12check.materialize(sys.argv[1], crate)
        for name, (path, old, new) in FAULTS.items():
            source = crates[name] / path
            need(source.read_text().count(old) == 1, f"one place to edit for the fault: {name}")
            source.write_text(source.read_text().replace(old, new))
        core = [k12check.ROOT / "emu/api.cpp", k12check.ROOT / "emu/cuda_emu.cpp", k12check.ADAPTER / "runtime.cpp"]
        for name, built in zip(crates, pool.map(lambda n: k12check.compile_in(crates[n], HERE / "probe.cpp", out / n / "probe", core), crates)):
            need(built.returncode == 0, f"the {name} build", built.stderr)

        def play(job):
            build, name, sms = job
            run = subprocess.run([str(out / build / "probe"), str(sms)], input=data[name], capture_output=True, timeout=600)
            return run.returncode, run.stderr.decode(errors="replace"), run.stdout
        jobs = [("good", name, sms) for name in ("flat", "shuffled") for sms in SIZES]
        jobs += [("page number", "flat", 48), ("page number", "shuffled", 48), ("merge", "shuffled", 20), ("merge", "shuffled", 48)]
        said = dict(zip(jobs, pool.map(play, jobs)))
    got = {}
    for job, (code, text, report) in said.items():
        need(code == 0 and not text, f"the {job[0]} build ends by itself, {job[1]}, {job[2]} SMs", f"exit {code} {text[:400]}")
        got[job] = decode(report, {"KV rows": KV, "index keys": KEY})
    fresh = lambda: {"near a tie": 0, "other than the nearest": 0}

    tables = {"flat": range(e.PAGES), "shuffled": e.shuffled()}
    for sms in SIZES:
        for name in tables:
            stats, one = fresh(), got["good", name, sms]
            wrong = differ(want[name], one, sms, stats)
            need(not wrong, f"{name}, {sms} SMs: {len(one['launches'])} launches, and every field is what the oracle said",
                 ", ".join(wrong))
            print(f"   of {3 * ROW} K12 outputs, {stats['near a tie']} near a BF16 tie and {stats['other than the nearest']} on its other side")
            failed, far = consumer(one, want["flat"], tables[name])
            need(not failed, f"  the consumer's own assertions hold; K12 is at most {far:.1e} off", ", ".join(failed))
        flat, shuffled = got["good", "flat", sms], got["good", "shuffled", sms]
        need(all(flat[n] == shuffled[n] for n in flat if n not in ("KV rows", "index keys")), "  the table changes no other byte")
    few, flat, shuffled = got["good", "shuffled", 20], got["good", "flat", 48], got["good", "shuffled", 48]
    other = [n for n in few if few[n] != shuffled[n]]
    need("launches" in other and set(other) <= {"launches", OUTPUTS[1]}, "20 and 48 SMs differ in the launches and at most in the split K12")
    pairs = zip(struct.iter_unpack("<H", few[OUTPUTS[1]]), struct.iter_unpack("<H", shuffled[OUTPUTS[1]]))
    print(f"   {sum(a != b for a, b in pairs)} of its outputs are not the same")
    need(differ(want["shuffled"], shuffled, 20, fresh()) == ["launches"], "the launches of 48 SMs are not taken for those of 20")

    need(got["page number", "flat", 48] == flat, "the wrong page number changes nothing without a table")
    bad = got["page number", "shuffled", 48]
    wrong = differ(want["fault"], bad, 48, fresh())
    need(not wrong, "through the table it leaves what the oracle said for it, in every field", ", ".join(wrong))
    found = differ(want["shuffled"], bad, 48, fresh())
    need(found and set(moved) <= set(found), f"the comparison finds it, in {', '.join(found)}")
    failed, _ = consumer(bad, want["flat"], tables["shuffled"])
    need(failed, f"so do the consumer's assertions, in {', '.join(failed)}")

    need(got["merge", "shuffled", 20] == few, "the wrong merge changes nothing with 20 SMs")
    bad = got["merge", "shuffled", 48]
    wrong = differ(want["merge"], bad, 48, fresh())
    need(not wrong, "with 48 it leaves what the oracle said for it, in every field", ", ".join(wrong))
    need(differ(want["shuffled"], bad, 48, fresh()) == [OUTPUTS[1]], "the comparison finds it, in the split K12 alone")
    failed, _ = consumer(bad, want["flat"], tables["shuffled"])
    need(failed == [OUTPUTS[1]], "so do the consumer's assertions", ", ".join(failed))

    for name in [*want["shuffled"][0], *OUTPUTS]:
        touched = bytearray(shuffled[name])
        if name in OUTPUTS:
            at = max(range(0, 3 * ROW, 2), key=lambda i: abs(e.k12.bf16_value(touched[i] | touched[i + 1] << 8)))
            touched[at] ^= 8
        else:
            touched[len(touched) // 2] ^= 1
        need(differ(want["shuffled"], {**shuffled, name: bytes(touched)}, 48, fresh()) == [name], f"one changed bit is refused: {name}")
    print("K11 and K12 at the end of a native window: one synthetic CPU case. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
