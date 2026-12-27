# SPDX-License-Identifier: Apache-2.0
"""K03 integer batch stops at the raw L2 hint by default, at s8 MMA with the checked adapter.

    python3 -IB tests/k03_batch_prefetch/check.py SPARKPLUG_GIT_REPOSITORY"""

import hashlib
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
CRATE = "crates/sparkplug-cuda"
ROOT = Path(__file__).resolve().parents[2]
FLAGS = "-std=c++17 -O0 -g -no-pie -Wno-attributes -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -ftrivial-auto-var-init=zero".split()
SITE = ("k03_batch.cu", 117)  # asm volatile("prefetch.global.L2 [%0];" ...) in the lambda `ahead`
MMA = ("k03_batch.cu", 51)  # the next instruction the emulator does not have: the s8 mma
STOP = r"cuda_emu: an instruction the emulator does not have \(block 0\.0\.0, thread \d+, warp \d+, lane (\d+)\)\n"
# rows, n, k and the lanes that prefetch, `kLines` in the source: one call for each k_linear_u4_batch<NS, W> of the launcher
CALLS = {"<2, 24>": (4, 64, 6144, 10), "<3, 24>": (6, 128, 512, 10), "<4, 24>": (8, 128, 512, 10), "<6, 16>": (9, 128, 512, 10),
         "<8, 16>": (16, 128, 512, 19), "<12, 16>": (24, 128, 512, 10), "<16, 8>": (32, 128, 512, 10)}
SEEDS = (0x9E3779B97F4A7C15, 1, 2, 3)
# Every Sparkplug file that the compiler reads for this program.
SOURCES = {
    f"{CRATE}/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    f"{CRATE}/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    f"{CRATE}/kernels/fp8.cuh": "d5ae07cabb52604fea31370b0d279ffa985028f9a2599ec0121cd69588bf1f3a",
    f"{CRATE}/kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    f"{CRATE}/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    f"{CRATE}/kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    f"{CRATE}/kernels/k04_fp8.cu": "30690a65307768351c9e35cd87c04ce84f6033ff9facd66b32eb57f8a376ff42",
    f"{CRATE}/kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    f"{CRATE}/shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}
# Only this expression in the already hash-checked batch source. A macro over
# arbitrary GNU asm tokens would discard the address along with the constraint.
ADDRESS = ("lane + 1u < kLines ? tp + (uint64_t)line * 128u : "
           "tp + (uint64_t)G * 288u + ((g0 + (f - f / span * span)) >> 4) * 128u")
RAW = f'asm volatile("prefetch.global.L2 [%0];" ::"l"({ADDRESS}));'
CHECKED = f"emu::PrefetchRange{{emu::B.weights, emu::B.weight_bytes}}.hint({ADDRESS});"


class Wrong(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Wrong(what)


def run(*command, timeout=300):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=timeout)


def tool(*command):
    r = run(*command)
    if r.returncode:
        sys.exit(f"FAIL {command[0]}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


def closure(depfiles, consumer, sources=SOURCES):
    """The files behind the program are the pinned Sparkplug sources, files of this repository and system headers."""
    seen = set()
    for depfile in depfiles:
        for name in depfile.read_text().replace("\\\n", " ").split(":", 1)[1].split():
            path = Path(name).resolve()
            if path.is_relative_to(consumer):
                seen.add(str(path.relative_to(consumer)))
            else:
                need(any(path.is_relative_to(p) for p in (ROOT / "emu", ROOT / "adapters/sparkplug", ROOT / "tests", "/usr/include", "/usr/lib/gcc")),
                     f"a dependency from elsewhere: {path}")
    need(seen == set(sources), f"other Sparkplug files than the pinned ones: {sorted(seen ^ set(sources))}")
    for name, digest in sources.items():
        need(hashlib.sha256((consumer / name).read_bytes()).hexdigest() == digest, f"not the pinned bytes: {name}")


def call(exe, rows, n, k, seed):
    """How the process ended, its message, what it had written, the innermost line of a Sparkplug file on its stack, and the kernel."""
    r = run(exe, rows, n, k, seed)
    first, *stack = r.stdout.splitlines() or [""]
    end = re.fullmatch(r"(aborted|returned) inputs (\d+) shared (\d+) parts (\d+) y (\d+)", first)
    need(end, f"no report: exit {r.returncode} {r.stdout}{r.stderr}")
    site = kernel = None
    if stack:
        frames = tool("addr2line", "-Cfi", "-e", exe, *(hex(int(a, 16) - 1) for a in stack))
        site = re.search(rf"/{CRATE}/\S*?([^/\s]+):(\d+)", frames)
        site = site and (site[1], int(site[2]))
        kernel = re.search(r"k_linear_u4_batch(<\d+, \d+>)", frames)
        kernel = kernel and kernel[1]
    return r.returncode, r.stderr, dict(zip(("inputs", "shared", "parts", "y"), map(int, end.groups()[1:]))), site, kernel


def closed(result, name, lanes):
    """The claim of this test about one call."""
    code, message, written, site, kernel = result
    need(code == -signal.SIGABRT, f"the kernel went on to the end: exit {code}, {written}")
    at = re.fullmatch(STOP, message)
    need(at, f"another message: {message}")
    need(site == SITE, f"stopped at {site}, not at {SITE}: {written}")
    need(kernel == name, f"in {kernel}, not in {name}")
    need(int(at[1]) < lanes, f"lane {at[1]} has no prefetch")
    need(not any(written.values()), f"written before the stop: {written}")
    return int(at[1])


def advanced(result, name):
    code, message, written, site, kernel = result
    need(code == -signal.SIGABRT and re.fullmatch(STOP, message) and site == MMA and kernel == name,
         f"expected s8 MMA in {name}: {result}")
    need(written["shared"] and not any(written[k] for k in ("inputs", "parts", "y")), f"wrong writes at s8 MMA: {written}")
    return written["shared"]


# The digest covers all four lines, including constraints, C pairing and final LF.
ASM_SHA = "c1b17df9da0750460877399d97842f92daf1e7d55275bfb2a30029804a1fc7a0"
BIND = "  emu::mma_m16n8k32_s8s8(d, a, b0, b1, c_lo, c_hi);\n  k03_probe::observe(d);\n\n\n"
MARK = "K03 s8 first group: 384 registers checked\n"


def lower(text):
    asm = "".join(text.splitlines(keepends=True)[50:54])
    need(hashlib.sha256(asm.encode()).hexdigest() == ASM_SHA and text.count(asm) == 1, "unsupported s8 site")
    need(text.count(RAW) == 1 and hashlib.sha256(text.encode()).hexdigest() == SOURCES[f"{CRATE}/kernels/{MMA[0]}"],
         "different batch source")
    return text.replace(RAW, CHECKED).replace(asm, BIND)


def s8_ladder(out, consumer, program, rest):
    path = f"{CRATE}/kernels/{MMA[0]}"
    batch = consumer / path
    original = batch.read_bytes()
    text = original.decode()
    bound = lower(text)
    name = "<2, 24>"
    shape = CALLS[name][:3]

    def build(label, data):
        batch.write_bytes(data.encode())
        try:
            exe = program(label, MMA[0], "-include", "prefetch_l2.h", "-include", Path(__file__).with_name("s8_observer.h"))
            digest = hashlib.sha256(batch.read_bytes()).hexdigest()
            closure([out / f"{label}_batch.d", *(obj.with_suffix(".d") for obj in rest)], consumer, {**SOURCES, path: digest})
            print(f"{label} staged SHA-256 {digest}", flush=True)
            return exe
        finally:
            batch.write_bytes(original)

    def check(exe, seed, fault=None):
        result = call(exe, *shape, seed)
        code, message, written, site, kernel = result
        print(exe.name, shape, seed, result, flush=True)
        need(code == -signal.SIGABRT and kernel == name and written["shared"] > 0
             and not any(written[k] for k in ("inputs", "parts", "y")), f"wrong termination or changes: {result}")
        if fault == "bias":
            need(message.startswith("cuda_emu: K03 s8 register mismatch (") and site == (MMA[0], 52), "missed C fault")
            return
        need(message.startswith(MARK) == (fault is None), "wrong progress through first group")
        race = re.match(r"cuda_emu: a data race in shared memory at byte \d+: no barrier orders this (read|write) "
                        r"\(code (0x[0-9a-f]+)\) and the (read|write) \(code (0x[0-9a-f]+)\) by thread \d+ ",
                        message.removeprefix(MARK))
        need(race, "missing race diagnosis")
        frames = tool("addr2line", "-e", exe, race[2], race[4])
        lines = re.findall(r"/k03_batch\.cu:(\d+)", frames)
        need(len(lines) == 2 and site == (MMA[0], int(lines[0])), f"unexpected accesses: {frames}")
        pair = {race[1]: int(lines[0]), race[3]: int(lines[1])}
        print("accesses", pair, flush=True)
        allowed = [(209, 197)] if fault is None else [(208, 198), (209, 197)]
        need((pair.get("read"), pair.get("write")) in allowed, f"wrong race: {pair}")

    sat = text.replace("row.col.s32.s8", "row.col.satfinite.s32.s8")
    for variant in (sat, text.replace(".s8.s8.", ".u8.s8."), text.replace("%10,%10", "%10,%11"),
                    text.replace('"r"(b1)', '"r"(b0)'), text + "\n"):
        try:
            lower(variant)
        except Wrong as why:
            print("ok refused", why)
        else:
            raise Wrong("accepted changed instruction or source")

    # Leave the unsupported instruction raw and require the ordinary PTX trap.
    raw = build("satfinite", sat.replace(RAW, CHECKED))
    result = call(raw, *shape, SEEDS[0])
    print("satfinite", result, flush=True)
    advanced(result, name)
    exe = build("s8", bound)
    for seed in SEEDS:
        check(exe, seed)
    check(build("bias", bound.replace("b1, c_lo, c_hi);", "b1, 0, 0);")), SEEDS[0], "bias")
    # A shuffle brings lanes together, but cannot publish the scratch stores.
    for label, sync in (("missing", ""), ("shuffle", "(void)__shfl_xor_sync(0xffffffffu, lane, 1);")):
        check(build(label, bound.replace("__syncwarp();", sync)), SEEDS[0], label)
    print("ok K03 s8 first-stop ladder only", flush=True)


def main(repo, s8_only=False):
    with tempfile.TemporaryDirectory(prefix="k03-prefetch-") as temp:
        out = Path(temp).resolve()
        consumer = out / "sparkplug"
        consumer.mkdir()
        tree = tool("git", "--no-replace-objects", "-C", repo, "ls-tree", "-r", "--name-only", COMMIT, "--", *(f"{CRATE}/{d}" for d in ("kernels", "include", "shim")))
        for name in tree.splitlines():
            (consumer / name).parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{COMMIT}:{name}"], capture_output=True, check=True, timeout=30)
            (consumer / name).write_bytes(blob.stdout)
        crate = consumer / CRATE
        paths = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", crate / "kernels", crate / "include", crate / "shim")
        include = [f"-I{p}" for p in paths]
        kernel = ROOT / "tests/k03_primitives/kernel.cpp"

        def compile(name, source, *defines):
            if s8_only:
                if name == "stop":  # host only, including the post-abort inspection of shared bytes
                    defines += ("-DSPARKPLUG_EMU_NO_KERNEL",)
                elif name not in ("emu", "races"):
                    defines += ("-DSPARKPLUG_EMU_SHARED_RACES", "-fsanitize=thread", "-fno-lto",
                                "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset")
            tool("g++", *FLAGS, *include, *defines, "-MD", "-MF", out / f"{name}.d", "-c", source, "-o", out / f"{name}.o")
            return out / f"{name}.o"

        rest = [compile("linear", kernel, '-DSOURCE="k03_linear.cu"', "-DREGION=linear_region"),
                compile("fp8", kernel, "-DFP8", '-DSOURCE="k04_fp8.cu"', "-DREGION=fp8_region"), compile("stop", ROOT / "tests/k03_batch_prefetch/stop.cpp"),
                compile("runtime", ROOT / "adapters/sparkplug/runtime.cpp"), compile("emu", ROOT / "emu/cuda_emu.cpp")]

        def program(name, source, *extra):
            exe = out / name
            tool("g++", "-no-pie", "-Wl,--no-undefined", compile(f"{name}_batch", kernel, "-DBATCH", *extra, f'-DSOURCE="{source}"', "-DREGION=batch_region"), *rest, "-o", exe)
            return exe

        if s8_only:
            rest.append(compile("races", ROOT / "emu/shared_races.cpp"))
            return s8_ladder(out, consumer, program, rest)

        probe = out / "range"
        tool("g++", *FLAGS, *include, ROOT / "tests/k03_batch_prefetch/range.cpp", out / "emu.o", "-o", probe)
        tool(probe, 0)
        for k in range(1, 7):
            r = run(probe, k)
            need(r.returncode == -signal.SIGABRT and r.stderr.startswith("cuda_emu: prefetch.global.L2: outside the bound global buffer "),
                 f"bad address control {k}: {r.stderr}")
        print("ok 32 in-range addresses and guards intact, six address/context refusals")

        exe = program("unchanged", "k03_batch.cu")
        depfiles = [out / f"{n}.d" for n in ("unchanged_batch", "linear", "fp8", "stop", "runtime", "emu")]
        closure(depfiles, consumer)
        text = (crate / "kernels/k03_batch.cu").read_text()
        lines = text.splitlines()
        need("prefetch.global.L2" in lines[SITE[1] - 1] and text.count("prefetch.global.L2") == 1, "the prefetch is elsewhere")
        print(f"ok {len(SOURCES)} Sparkplug files at {COMMIT[:8]} are the whole closure", flush=True)

        changed = crate / "kernels/k03_batch.cu"
        pinned = changed.read_bytes()
        changed.write_bytes(pinned + b"\n")
        try:
            closure(depfiles, consumer)
        except Wrong as wrong:
            need(str(wrong) == f"not the pinned bytes: {CRATE}/kernels/k03_batch.cu", str(wrong))
        else:
            raise Wrong("the closure accepts a changed kernel file")
        changed.write_bytes(pinned)
        print("ok the closure refuses a changed kernel file", flush=True)

        for name, (rows, n, k, lanes) in CALLS.items():
            at = [closed(call(exe, rows, n, k, seed), name, lanes) for seed in SEEDS]
            print(f"ok k_linear_u4_batch{name}, {rows} rows, {n} x {k}: {SITE[0]}:{SITE[1]}, lanes {at}, nothing written", flush=True)

        need(lines[SITE[1] - 1].strip() == RAW, "unsupported prefetch spelling or operand")

        def staged(label, replacement):
            data = text.replace(RAW, replacement).encode()
            changed.write_bytes(data)
            try:
                binary = program(label, SITE[0], "-include", "prefetch_l2.h")
                pins = {**SOURCES, f"{CRATE}/kernels/{SITE[0]}": hashlib.sha256(data).hexdigest()}
                closure([out / f"{label}_batch.d", *depfiles[1:]], consumer, pins)
                print(f"ok {label} staged SHA-256 {hashlib.sha256(data).hexdigest()}", flush=True)
                return binary
            finally:
                changed.write_bytes(pinned)

        checked = staged("checked", CHECKED)
        for name, (rows, n, k, _) in CALLS.items():
            shared = [advanced(call(checked, rows, n, k, seed), name) for seed in SEEDS]
            print(f"ok {name} s8 MMA at {MMA}, only shared changed: {shared}", flush=True)

        def sample(binary):
            return call(binary, *CALLS["<6, 16>"][:3], SEEDS[0])

        bad = sample(staged("empty", CHECKED.replace("emu::B.weight_bytes", "0")))
        need(bad[0] == -signal.SIGABRT and bad[1].startswith("cuda_emu: prefetch.global.L2: outside the bound global buffer ")
             and bad[3] == SITE and not any(bad[2].values()), f"empty weight range: {bad}")
        print("ok empty range refused at prefetch, nothing written")
        variant = sample(staged("unsupported", RAW.replace("global.L2", "global.L1")))
        closed(variant, "<6, 16>", 10)
        # Deliberately disable both traps in this translation unit only.
        skip = out / "skip.inc"
        skip.write_text('#undef asm\n#undef volatile\n#define asm(...) ((void)0)\n#define volatile(...) ("")\n#include "k03_batch.cu"\n')
        fell = sample(program("skip", skip))
        need(fell[0] == 0 and not fell[1] and fell[2]["parts"] and fell[2]["y"], f"skip all PTX: {fell}")
        for label, result in (("unsupported L1", variant), ("skip all PTX", fell)):
            try:
                advanced(result, "<6, 16>")
            except Wrong as wrong:
                print(f"ok refused {label}: {wrong}", flush=True)
            else:
                raise Wrong(f"{label} accepted as s8 MMA")


if __name__ == "__main__":
    if len(sys.argv) != 2 and sys.argv[2:] != ["--s8-only"]:
        sys.exit("usage: check.py SPARKPLUG_GIT_REPOSITORY [--s8-only]")
    try:
        main(Path(sys.argv[1]).resolve(strict=True), len(sys.argv) == 3)
    except Wrong as wrong:
        sys.exit(f"FAIL {wrong}")
