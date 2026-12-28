"""Opt-in local CPU checks using a caller-supplied public Sparkplug checkout."""
import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
TREE = "f688c6de6ebe4e64ac78c69d02832eeffecf7f20"


@dataclass(frozen=True)
class Fixture:
    pattern: str
    expected: list
    git: bool = False  # give it the checkout, not the snapshot: it checks its own pins
    script: str = "check.py"
    exit_code: int = 0


def numbers(n):
    return [str(i) for i in range(1, n + 1)]


K08_ROOMS = ((12, 1), (5, 3), (1, 12), (15, 1))  # scratch room in experts, batches of the 12 experts

# The children own the numerical comparisons. Check the ordered result roster
# here too, including the Git-backed kernel checks, not just a zero exit.
FIXTURES = {
    "k05_router": Fixture(r"^PASS (\d+) seeds .+ bytes [1-9]\d* sha256 [0-9a-f]{64}$", ["0", "1", "2", "3", "4"]),
    "k06_batch": Fixture(r"^(\w+): MATCH$", ["impulse", "window", "edges"]),
    "k06_line": Fixture(r"^(\w+): MATCH$", ["single", "impulse", "window", "edges"]),
    "k09_gdp": Fixture(r"^ok case (\d+), .+: [1-9]\d* outputs and ", numbers(7), git=True),
    "k13_head_post": Fixture(r"^K13 launcher and k_head_post, (\d+) cases: MATCH ", ["35"]),
    "k04_e4m3": Fixture(
        r"^ok k_fp8_quant (converted(?:_ptx)?, 13 x \d+, \d+ blocks: \d+ bytes)$",
        [f"{mode}, 13 x {k}, {blocks} blocks: {13 * (k + 16)} bytes"
         for k in (64, 576, 4096) for blocks in (1, 5, 13) for mode in ("converted", "converted_ptx")],
        git=True),
    "k06_reduce": Fixture(r"^(\w+): MATCH, \d+ words of y, ", "closed nano widest narrow special skipped single".split()),
    "k06_reduce_fma": Fixture(
        r"^(.+, \w+): \[",
        [f"{build}, {case}" for build in ("unchanged", "fused", "summed in FP64", "only a thread's first square fused",
                                          "switch", "switch that rounds twice", "switch that sums in FP64")
         for case in ("pair", "sticky", "swapped", "width", "gb10_ring", "gb10_moe")]),
    "k07_ring": Fixture(r"^(\w+): MATCH$", ["empty", "closed", "chunks", "wrap"]),
    "k08_storage": Fixture(
        r"^(\w+ room=\d+ mode=\d+ status=\d+ launches=\d+ batches=\d+) ",
        [*(f"few room={room} mode=0 status=0 launches={2 * n + 1} batches={n}" for room, n in K08_ROOMS),
         *(f"boundary room=1 mode={mode} status={5 if mode == 2 else 4} launches=0 batches=0" for mode in range(1, 6)),
         *(f"{case} room=1 mode=6 status=0 launches=1 batches=0" for case in ("exp0", "exp255")),
         *(f"many room={room} mode=0 status=0 launches={2 * n + 1} batches={n}" for room, n in K08_ROOMS)],
        git=True),
    "k10_prefill": Fixture(r"^ok case (\d+), .+: [1-9]\d* outputs ", numbers(9), git=True),
    "p11_decode": Fixture(
        r"^ok case (\d+, \d+ rows from \d+ into entry [01]): the oracle's states to [0-9.e+-]+, "
        r"reads to [0-9.e+-]+, outputs to [01] BF16 step, conv windows exactly$",
        [f"{i}, {rows} rows from {start} into entry {entry}"
         for i, (rows, start, entry) in enumerate(((16, 48, 1), (17, 63, 1), (31, 7, 0), (70, 1000001, 0),
                                                  (70, 15, 1), (40, 33, 0), (33, 0, 1)))], git=True),
    "k11_extend": Fixture(r"^(.+)$", [
        "5 source hashes",
        "35 cases x 3 schedules: every byte of sel and the KV images; 47 KV rows stored, 4 declined",
        "24 refusals before a launch", "a launch of another kernel stops"], git=True),
    "k12_smqa": Fixture(r"^ok case (\d+), .+: [1-9]\d* outputs, .+; the same bits in 6 runs$", numbers(7), git=True),
    "k13_screen_rows": Fixture(r"^fill (0x\w+, seeds \d and \d): [1-9]\d* bytes match in both runs$",
                               [f"{fill}, seeds {i} and {i+1}" for fill in ("0xee", "0x11") for i in (1, 2)]),
    "k13_l1_route": Fixture(r"^as predicted: 5 cases, fill (0x\w+, seed \d): exit 0, 35888 bytes, equal *$",
                            [f"{fill}, seed {i}" for fill in ("0xee", "0x11") for i in (1, 2, 3)], exit_code=4),
    "k14_weights": Fixture(r"^(\w+ \d+) exact matches$", ["exp 12", "weights 208", "draw 36"], git=True),
    "k14_verify": Fixture(r"^(PASS .+)$", ["PASS 8 pins, 456 VERIFY, 4 CUDA boundaries, 6 greedy + VERIFY, 8 refusals"],
                          git=True, script="verify.py"),
    "l1_route": Fixture(r"^refused: (.+?): exit -6, ", ["a draft with confidence", "a sampled draft",
                                                       "a head off the 4-bit integer path"]),
    "l1_mma_route": Fixture(
        r"^as predicted: (.+), 6 runs, candidates \[[0-9, ]+\]: equal$",
        [f"{case}, {order}"
         for case in ("four rows", "one row", "more candidates than blocks", "an infinite scale")
         for order in ("ascending", "descending", "seeded:7")]),
    # The arithmetic of two helpers that K10 uses. No kernel runs.
    "in_range": Fixture(r"^ok found: (.+?) \(", [
        "rcp_in_range without its correction", "sqrt_in_range without its correction",
        "sqrt_in_range with half the correction", "rcp_in_range with a residual that rounds",
        "only the nearest reciprocal allowed", "no reciprocal above the nearest", "a tighter bound for the root",
        "the first answer taken without the others"], git=True),
}


def check_p11(lines):
    # The child checks the bounds. A different libm may change the answer hash
    # and cause case 6 to fail without the frozen-answer allowance.
    setup = ["ok 6 pinned files, unchanged"] * 2
    setup.extend(f"ok one place for the fault {fault}" for fault in ("early", "swapped", "unfused", "shared"))
    setup.extend(f"ok builds: {build}" for build in (
        "good k10", "good k09", "early k10", "swapped k10", "unfused k10", "shared k10", "shared k09"))
    if (len(lines) < 2 or not re.fullmatch(r"ok inputs [0-9a-f]{64} as frozen", lines[0])
            or not re.fullmatch(r"ok answers [0-9a-f]{64}(?: as frozen|: not the frozen ones[.].+)", lines[1])
            or lines[2:2 + len(setup)] != setup):
        raise RuntimeError("p11_decode: incomplete source or build evidence")

    rest = lines[2 + len(setup):]
    distance = r"[0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?"
    for case in FIXTURES["p11_decode"].expected:
        checks = ("one pass leaves K09's bits", "passes of 15, 2, 13 and 1 rows leave K09's bits",
                  "a checkpoint only if the pass reaches the grid")
        metric = rf"case {case}: final state relative L2 raw={distance} tested={distance}"
        if (len(rest) < 5 or rest[:3] != [f"ok case {case}: {check}" for check in checks]
                or not re.fullmatch(metric, rest[3])
                or not rest[4].startswith(f"ok case {case}: the oracle's states to ")):
            raise RuntimeError(f"p11_decode: incomplete comparisons for {case}")
        rest = rest[5:]

    controls = ("ok early: only the checkpoint's state differs", "ok swapped: in case 1 only",
                "ok swapped: case 0 cannot find it", "ok unfused: other bits than K09's",
                "ok shared: K10 and K09 agree to the bit, and only the oracle finds it")
    if (len(rest) != len(controls) + 1 or not all(line.startswith(prefix) for line, prefix in zip(rest, controls))
            or rest[-1] != "K10 against K09, synthetic, on the CPU. The fused kernel does not run. "
                           "No device parity and no production coverage."):
        raise RuntimeError("p11_decode: incomplete fault evidence or missing scope")


def check_link_gate(lines):
    # Only the K03 link is open. The tagged L1 calls still have to match,
    # and all six refusal paths must be observed under each scheduler seed.
    switches = {
        "nothing": [],
        "SPARKPLUG_EMU_SHORT2": ["make_short2", "short2"],
        "SPARKPLUG_EMU_SHFL_DOWN_SYNC": ["__shfl_down_sync"],
        "SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR": ["__syncthreads_or"],
        "SPARKPLUG_EMU_ENABLE_DSUB_RN": ["__dsub_rn"],
    }
    refusals = [
        ("a draft with confidence", "-6, cuda_emu: k13_l1_route: REFUSED: expf of a draft's confidence ("),
        ("a sampled draft", "-6, cuda_emu: k13_l1_route: REFUSED: k_pick_draw ("),
        ("a head off the 4-bit integer path", "-6, cuda_emu: l1_route: REFUSED: k_rescore_mma ("),
        ("a draft without confidence (full)", "5, k13_l1_route: REFUSED: spk_linear_launch (K03) is not linked"),
        ("a draft without confidence (x)", "0, L1: needs x, the approx scratch, the candidate buffers and an output"),
        ("a draft without confidence (untagged x)", "0, K13 screen: needs x and the step control block"),
    ]
    prefixes = [f"as predicted: without {switch}: exit {int(bool(missing))}, missing {missing} at "
                for switch, missing in switches.items()]
    expected = [f"as predicted: {case}, seed {seed}: exit {result}"
                for case, result in refusals for seed in (1, 2, 3)]
    if (len(lines) != 31 or not all(line.startswith(prefix) for line, prefix in zip(lines, prefixes))
            or lines[5] != "as predicted: K13 with its screen and L1, unresolved: ['spk_linear_launch']"
            or not all(line.startswith(prefix) for line, prefix in zip(lines[12:-1], expected))
            or lines[-1] != "K13 L1 ROUTE MATCHES; K13 LINK OPEN: only spk_linear_launch is missing"):
        raise RuntimeError("k13_l1_route: unexpected link gate evidence")


def validate(name, code, output):
    fixture = FIXTURES[name]
    if code != fixture.exit_code:
        raise RuntimeError(f"{name} exited {code}, expected {fixture.exit_code}")
    if "NOT_RUN" in output or "UNRESOLVED DEPENDENCY" in output:
        raise RuntimeError(f"{name}: required launch path unavailable")
    seen = re.findall(fixture.pattern, output, re.MULTILINE)
    if seen != fixture.expected:
        raise RuntimeError(f"{name}: expected {fixture.expected}, got {seen}")
    lines = output.splitlines()
    if name == "p11_decode":
        check_p11(lines)
    if name == "l1_mma_route":
        refused = re.findall(r"^as predicted: (.+, seed \d): exit -6, .+l1_mma_route: REFUSED:", output, re.MULTILINE)
        expected = [f"{case}, seed {seed}" for case in (
            "a head on the 4-bit integer path", "a draft with confidence", "a sampled draft") for seed in (1, 2, 3)]
        if (len(lines) != 23 or refused != expected
                or not lines[-2].startswith("as predicted: scales 16 times larger: no expected bytes, ")
                or lines[-1] != "L1 MMA ROUTE MATCHES. Synthetic CPU cases only. No device parity and no production coverage."):
            raise RuntimeError("l1_mma_route: incomplete comparisons or refusals")
    if name == "k13_l1_route":
        check_link_gate(lines)
    if name == "k13_screen_rows":
        refused = re.findall(r"^refused: (.+?): ", output, re.MULTILINE)
        if refused != ["the audit's full head", "the default L2 hints, inline PTX"]:
            raise RuntimeError("k13_screen_rows: missing route refusals")
    if name == "k13_head_post" and len(re.findall(r"^fill .+ bytes match in both runs$", output, re.MULTILINE)) != 4:
        raise RuntimeError("k13_head_post: missing fill/seed comparisons")
    required = {
        "k04_e4m3": ["ok every FP32 value of sign + up to infinity: 2139095041 values",
                     "ok every FP32 value of sign - up to infinity: 2139095041 values",
                     "ok k04_fp8.cu compiles unchanged in 7 builds",
                     "ok k_fp8_quant refuses a row with BF16 7f81"],
        "k06_reduce": ["refusals: 24 of 24", "empty: stopped, as it must", "wide: stopped, as it must"],
        "k06_reduce_fma": [
            *(f"refused, {case}: True" for case in (
                "a line more before it", "another value squared", "two sums on the line", "no product", "a difference",
                "three factors", "another term", "one factor another value", "no sum")),
            *(f"switch, tests/k06_reduce {case}: (None, 0)" for case in FIXTURES["k06_reduce"].expected),
            "switch, words of out checked only to be NaNs: 717",
            *(f"out on a GB10 {case}: ['once']" for case in ("gb10_ring", "gb10_moe")),
            "PASS: the emulator rounds twice, and once with the switch. On a GB10 two rows were those of one rounding"],
        "k07_ring": ["refusals: 19 of 19", "raw PTX: stopped, as it must", "no_ring: stopped, as it must"],
        "k08_storage": ["rejected code exit=1 records byte=38449986 want=c1 got=d1",
                        "rejected scale exit=1 records byte=40026769 want=72 got=73", "PASS synthetic K08 storage only"],
        "k10_prefill": ["ok 6 pinned files, unchanged", "ok stops, no output: the unchanged k_gdp_prep_scan"],
        "k12_smqa": ["ok 5 pinned files, unchanged", "K12: synthetic CPU cases only. No device parity and no production coverage."],
        "k13_screen_rows": ["K13 screen and rescore, 21 cases: MATCH"],
        "k14_weights": ["8 source hashes, 7 expected missing-name refusals",
                        "temperature rejected, unsupported PTX and nonfinite draft aborted"],
        "l1_route": ["L1 launcher to pick, 5 cases, 2 fills, 3 seeds: MATCH"],
        "in_range": [
            "ok 4 pinned files, unchanged",
            "ok all significands: rcp_in_range has one answer, the correctly rounded one, but for 32 of 2^23; "
            "sqrt_in_range but for 2 of 2^24. The instructions themselves never have one: 3 to 4 results and 2 to 5",
            "ok rcp stops at each of the 32 open significands, scaled too",
            "ok sqrt stops at each of the 2 open significands, scaled too",
            "rcp_in_range and sqrt_in_range alone. No kernel ran. No device parity and no production coverage."],
    }
    for line in required.get(name, ()):
        if lines.count(line) != 1:
            raise RuntimeError(f"{name}: expected once: {line}")


def stage(source, dest, env):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", source, *args],
                                       env=env, text=True, timeout=30)

    if not (source / ".git").exists() or Path(git("rev-parse", "--show-toplevel").strip()) != source:
        raise ValueError(f"expected a Sparkplug checkout root at {source}")
    actual = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    if actual != [COMMIT, TREE]:
        raise ValueError(f"expected Sparkplug {COMMIT} tree {TREE}, got {actual}")

    # Copy only tracked inputs. Check the same bytes we write, even for
    # assume-unchanged files. Untracked headers cannot shadow an include.
    crate = "crates/sparkplug-cuda"
    paths = [f"{crate}/{part}" for part in ("kernels", "include", "shim")]
    pins = (ROOT / "adapters/sparkplug/source.sha256").read_text().splitlines()
    paths.extend(line.split()[1] for line in pins)
    entries = git("ls-tree", "-r", TREE, "--", *paths).splitlines()
    if not entries:
        raise ValueError("no Sparkplug sources")
    total = 0
    for entry in entries:
        mode, kind, oid, name = entry.split(maxsplit=3)
        path = source / name
        if mode != "100644" or kind != "blob" or path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or non-regular source: {name}")
        data = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() != oid:
            raise ValueError(f"changed Sparkplug source: {name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        total += len(data)
    print(f"Staged {len(entries)} pinned files, {total} source bytes", flush=True)


def run(name, source, env, timeout):
    if timeout <= 0:
        raise TimeoutError("fixture budget exhausted")
    script = ROOT / "tests" / name / FIXTURES[name].script
    if not script.is_file():
        raise FileNotFoundError(script)
    cmd = [sys.executable, "-EB", script, source]
    with subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                          stdout=subprocess.PIPE) as child:
        try:
            output, _ = child.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise
    text = output.decode("utf-8")
    print(text, end="", flush=True)
    print(f"{name}: exit {child.returncode}, {len(output)} stdout bytes, sha256 {hashlib.sha256(output).hexdigest()}")
    validate(name, child.returncode, text)
    return child.returncode


def block_order(value):
    if value in ("ascending", "descending"):
        return value
    match = re.fullmatch(r"seeded:([0-9]+)", value)
    if not match or int(match[1]) > 0xffffffff:
        raise argparse.ArgumentTypeError("expected ascending, descending or seeded:UINT32")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, help=f"local Sparkplug checkout at {COMMIT}")
    parser.add_argument("--block-order", type=block_order, default="ascending",
                        help="ascending (default), descending or seeded:UINT32")
    parser.add_argument("fixtures", choices=FIXTURES, nargs="+")
    args = parser.parse_args()
    if not args.source.strip() or len(set(args.fixtures)) != len(args.fixtures):
        parser.error("provide a source and select each fixture only once")
    if args.block_order != "ascending" and "k08_storage" in args.fixtures:
        parser.error("k08_storage always runs in ascending block order")

    if args.block_order != "ascending" and "l1_mma_route" in args.fixtures:
        parser.error("l1_mma_route sets its own three block orders")

    start = time.monotonic()
    source = Path(args.source).resolve(strict=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    with tempfile.TemporaryDirectory(prefix="sparkplug-fixtures-") as tmp:
        env = dict(PATH=os.environ["PATH"], HOME=tmp, TMPDIR=tmp, LC_ALL="C",
                   GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
        snapshot = Path(tmp) / "source"
        stage(source, snapshot, env)
        print(f"Sparkplug {COMMIT} tree {TREE}, synthetic CPU checks only", flush=True)
        if args.block_order != "ascending":
            env["SPARKPLUG_EMU_BLOCK_ORDER"] = args.block_order
            print(f"Block order {args.block_order}", flush=True)
        link_open = False
        for name in args.fixtures:
            before = time.monotonic()
            print(f"Running {name}", flush=True)
            path = source if FIXTURES[name].git else snapshot
            code = run(name, path, env, 600 - (before - start))
            if code == 4:
                link_open = True
                status = "Expected open link gate (exit 4)"
            else:
                status = "Passed"
            print(f"{status} {name} in {time.monotonic() - before:.3f}s", flush=True)
    summary = f"Passed {len(args.fixtures)} CPU fixtures"
    if link_open:
        summary = f"Expected open link gate: k13_l1_route (exit 4). Other CPU fixtures passed: {len(args.fixtures) - 1}"
    print(f"{summary} in {time.monotonic() - start:.3f}s. No parity or certification credit.")
    return 4 if link_open else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"FAIL: {error}")
