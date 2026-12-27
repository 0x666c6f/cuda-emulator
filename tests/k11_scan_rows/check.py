# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's unchanged k_dsa_scan_rows (K11, a prefill's scan) against its step scan and against an integer oracle, on the CPU.

    python3 -IB tests/k11_scan_rows/check.py [--mutate] [--sanitize] [--nan] SPARKPLUG_GIT_REPOSITORY

The inputs are those of the Rust test dsa::the_scan_of_a_prefill_pass_writes_the_scores_of_a_steps_scan, except that no key code
is a NaN. --nan adds the test's own keys, with a test-local rule for what a NaN code becomes.
Exit 0: everything is as predicted. Exit 1: anything else."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ADAPTER, CORE = ROOT / 'adapters/sparkplug', ROOT / 'emu'
PIN = 'daa208b9142bcdd594e85aae89a371ba24d63e94'
CRATE = 'crates/sparkplug-cuda/'
FILES = ('kernels/k11_dsa.cu', 'kernels/common.cuh', 'kernels/spk_l2hint.cuh', 'include/sparkplug_cuda.h', 'shim/rt_internal.h')
RUST_TEST = (CRATE + 'tests/dsa.rs', '725f392ecfe3f49f4c846133e7f61827fe233cd7e52ef3e4ceee2ab05bd4691b')
TOPK, CAPACITY, STRIDE, IKB, UNSET = 512, 900, 1024, 132, 0x7FC01234
CASES = (500, 32, 32), (505, 61, 64), (480, 200, 64), (860, 64, 64), (0, 100, 64)  # start, rows, group: the Rust test's
# SMs, seed of the thread schedule, order of the blocks. With 20 SMs a block has at most one item, with 1 it has them all.
RUNS = (20, 1, 'ascending'), (20, 2, 'descending'), (3, 3, 'seeded:7'), (1, 4, 'ascending')
JOBS = 2


def need(ok, what):
    if not ok:
        sys.exit(f'FAIL {what}')


# ---- the Rust test's inputs

def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def h(i):
    v = i * 0x9E3779B97F4A7C15 & (1 << 64) - 1
    v = (v << 29 | v >> 35) & (1 << 64) - 1
    return (v * 0xBF58476D1CE4E5B9 & (1 << 64) - 1) >> 40


def noise(i):  # each step is exact in FP64 or, for one operation on two FP32, rounds as FP32 does
    return f32(f32(h(i) % 2001 / 1000.0) - 1.0)


def bf16(v):
    b = struct.unpack('<I', struct.pack('<f', v))[0]
    return b + 0x7FFF + (b >> 16 & 1) >> 16


def make_keys(finite):
    keys = bytearray(h(i) & 255 for i in range(CAPACITY * IKB))
    for r in range(CAPACITY):
        if finite or r % 50:
            for i in range(r * IKB, r * IKB + 128):
                if keys[i] & 127 == 127:
                    keys[i] ^= 1
        keys[r * IKB + 128:(r + 1) * IKB] = struct.pack('<f', 2.0 ** -(h(r + 5) % 13))
    return bytes(keys)


def queries(rows):
    q = struct.pack(f'<{rows * 512}H', *(bf16(noise(i + 11) * 2.0 ** (h(i + 3) % 9 - 4)) for i in range(rows * 512)))
    return q, struct.pack(f'<{rows * 4}f', *(f32(f32(0.05) * noise(i + 29)) for i in range(rows * 4)))


# ---- what is right

def fraction(sign, e, m, bits, bias):
    return (-1) ** sign * (Fraction(m, 1 << bits) + (e > 0)) * Fraction(2) ** ((e or 1) - bias)


def nearest(v):
    """The FP32 next to a rational of FP32's normal range, ties to even."""
    if not v:
        return v
    a, e = abs(v), 0
    e = a.numerator.bit_length() - a.denominator.bit_length()
    e -= a < Fraction(2) ** e
    unit = Fraction(2) ** (e - 23)
    return round(v / unit) * unit  # Fraction's round is to even


def by_rationals(keys, q, w, r, p):
    record = keys[p * IKB:(p + 1) * IKB]
    key = [fraction(c >> 7, c >> 3 & 15, c & 7, 3, 7) for c in record[:128]]
    scale, total = Fraction(struct.unpack('<f', record[128:])[0]), Fraction(0)
    for head in range(4):
        acc = Fraction(0)
        for d, b in enumerate(struct.unpack_from('<128H', q, (r * 4 + head) * 256)):
            acc = nearest(acc + fraction(b >> 15, b >> 7 & 255, b & 127, 7, 127) * key[d])
        weight = Fraction(struct.unpack_from('<f', w, (r * 4 + head) * 4)[0])
        total = nearest(total + nearest(weight * max(nearest(acc * scale), 0)))
    return struct.unpack('<I', struct.pack('<f', float(total)))[0]


class Want:
    """All a call has to leave behind, from the oracle's scores."""

    def __init__(self, case, keys, oracle):
        self.case, self.keys = case, keys
        start, rows, group = case
        self.q, self.w = queries(rows)
        p = run(oracle, data=struct.pack('<3I', rows, start, CAPACITY) + keys + self.q + self.w)
        need(p.returncode == 0 and len(p.stdout) == rows * CAPACITY * 4, f'oracle: {p.returncode} {p.stderr.decode()}')
        self.scores = array('I', p.stdout)
        self.sel, self.snapshots = array('i'), []
        buffer = array('I', [UNSET]) * (group * STRIDE)
        self.scored = self.tail = 0
        for first in range(0, rows, group):
            for r in range(first, min(first + group, rows)):
                visible = start + r + 1
                row = self.scores[r * CAPACITY:][:min(visible, CAPACITY)]
                if visible <= TOPK:
                    self.sel.extend([*range(visible), *[-1] * (TOPK - visible)])
                elif visible > CAPACITY:
                    self.sel.extend([-1] * TOPK)
                else:
                    buffer[(r - first) * STRIDE:(r - first) * STRIDE + visible] = row
                    self.scored += visible
                    values = array('f', row.tobytes())
                    self.sel.extend(sorted(sorted(range(visible), key=lambda p: (values[p], p))[-TOPK:]))
            self.snapshots.append(buffer.tobytes())
        self.sel = self.sel.tobytes()

    def data(self, sms, seed, prefill, nan):
        start, rows, group = self.case
        return struct.pack('<10I', sms, seed, prefill, start, rows, group, TOPK, CAPACITY, STRIDE, nan) + self.keys + self.q + self.w

    def launches(self, sms, prefill):
        """The launcher's rules, read from k11_dsa.cu: kernel, blocks, threads, shared bytes."""
        start, rows, group = self.case
        out = []
        for first in range(0, rows, group):
            n = min(group, rows - first)
            if not prefill:
                out += [('k_dsa_scan_step', 2 * sms, 256, 256 * 132 + 4 * 4 * 129 * 4), ('k_dsa_select_step', n, 512, 35984)]
                continue
            if start + first + n > TOPK:
                out.append(('k_dsa_scan_rows', sms, 256, 100096) if n >= 32 else ('scan', 2 * sms, 256, 256 * 132 + 4 * 4 * 129 * 4))
            out.append(('k_dsa_select', n, 512, 0))
        return out


# ---- mistakes: the text (once in the kernel, or in the file for the last ones) and what replaces it, on as many lines

SCAN = '__global__ void __launch_bounds__(256, 1) k_dsa_scan_rows(DsaP p) {\n'
FAULTS = {
    'the two dimensions of a word the other way round': ('__fmaf_rn(q[t][v], k[t][j], acc[v][j])', '__fmaf_rn(q[1u - t][v], k[1u - t][j], acc[v][j])'),
    'a head fused into the sum': ('score = __fadd_rn(score, __fmul_rn(hw[(wr + k) * kTileHeads + h], fmaxf(__fmul_rn(acc[k * kTileHeads + h][j], scale[s]), 0.0f)));',
                                  'score = __fmaf_rn(hw[(wr + k) * kTileHeads + h], fmaxf(__fmul_rn(acc[k * kTileHeads + h][j], scale[s]), 0.0f), score);'),
    'no maximum with zero': ('fmaxf(__fmul_rn(acc[k * kTileHeads + h][j], scale[s]), 0.0f)', '__fmul_rn(acc[k * kTileHeads + h][j], scale[s])'),
    "a lane's first scale for all its positions": ('scale[s]), 0.0f', 'scale[lane]), 0.0f'),
    "the first warp's head weights for all": ('hw[(wr + k) * kTileHeads + h]', 'hw[k * kTileHeads + h]'),
    "the first tile's rows of scores for all": ('(uint64_t)(in + wr + k) * p.stride', '(uint64_t)(wr + k) * p.stride'),
    "the first group's queries for all": ('const uint32_t ra = p.first + in;', 'const uint32_t ra = in;'),
    'queries staged once a block': ('if (g != staged) {', 'if (staged == 0xFFFFFFFFu) {'),
    'half a cell of keys': ('r * 4u + (d & 1u) * 2u;', 'r * 4u;'),
    'a row that sees just the top-k scored': ('seen <= p.topk', 'seen < p.topk'),
    'a row past the capacity scored': (' || seen > most) continue;', ') continue;'),
    'a position more than a row sees': ('c0 + s >= seen', 'c0 + s > seen'),
    'the last span left out': ('(base + p.group + kTileSpan - 1u) / kTileSpan', '(base + p.group) / kTileSpan'),
    'no barrier after the keys': ('    __syncthreads();\n    const uint32_t wr', '\n    const uint32_t wr'),
    'no barrier before the next item': ('    __syncthreads();\n  }\n}\n', '\n  }\n}\n'),
}
PAST = 'keys read past the capacity'  # reads into the page that is not there; no completed run shows it
PAST_EDIT, PAST_CASE = ('vlast < most ? vlast : most', 'vlast'), (860, 64, 64)
BOTH = {  # in what the two scans share: they agree, and only the oracle can object
    'the low key code twice': ('float f16_hi(uint32_t h) { return __half2float(__ushort_as_half((uint16_t)(h >> 16)))',
                               'float f16_hi(uint32_t h) { return __half2float(__ushort_as_half((uint16_t)(h & 0xFFFFu)))'),
}


# ---- building and running

def run(*cmd, data=None, order='ascending'):
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'SPARKPLUG_EMU_BLOCK_ORDER': order}
    return subprocess.run([str(c) for c in cmd], input=data, capture_output=True, timeout=180, env=env)


def sources(repository):
    pins = dict(reversed(line.split()) for line in (ADAPTER / 'source.sha256').read_text().splitlines())
    out = {}
    for name, pin in [(CRATE + n, pins[CRATE + n]) for n in FILES] + [RUST_TEST]:
        p = run('git', '--no-replace-objects', '-C', repository, 'show', f'{PIN}:{name}')
        need(p.returncode == 0, f'{name} is not in this repository at {PIN}')
        need(hashlib.sha256(p.stdout).hexdigest() == pin, f'pin mismatch: {name}')
        out[name.removeprefix(CRATE)] = p.stdout.decode()
    del out['tests/dsa.rs']  # pinned because the inputs above are a transcription of it
    return out


def compiler(tree, sanitize):
    flags = ['-std=c++17', '-O1', '-w', '-fno-fast-math', '-ffp-contract=off', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init']
    if sanitize:
        flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
    return ['g++', *flags, *(f'-I{p}' for p in (ADAPTER, CORE, CORE / 'include', *(tree / d for d in ('kernels', 'include', 'shim'))))]


def build(tmp, name, files, objects, edit=None, whole=False, sanitize=False):
    tree = tmp / name
    for path, text in files.items():
        if edit and path == 'kernels/k11_dsa.cu':
            lo = 0 if whole else text.index(SCAN)
            hi = len(text) if whole else text.index('\n}\n', lo) + 3
            part = text[lo:hi]
            need(part.count(edit[0]) == 1 and edit[0].count('\n') == edit[1].count('\n'), f'{name}: {part.count(edit[0])} times: {edit[0]}')
            text = text[:lo] + part.replace(*edit) + text[hi:]
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_text(text)
    p = run(*compiler(tree, sanitize), HERE / 'probe.cpp', *objects, '-Wl,--no-undefined', '-o', tree / 'probe')
    need(p.returncode == 0, f'{name} does not build\n{p.stderr.decode()[-3000:]}')
    return tree / 'probe'


class Got:
    def __init__(self, want, p):
        self.end = p.returncode
        self.said = p.stderr.decode()
        if self.end:
            return
        out, at = p.stdout, 12
        self.status, self.kept, n = struct.unpack_from('<3I', out)
        self.launches = []
        for _ in range(n):
            size, = struct.unpack_from('<I', out, at)
            self.launches.append((out[at + 4:at + 4 + size].decode(), *struct.unpack_from('<3I', out, at + 4 + size)))
            at += 16 + size
        self.sel = out[at:at + len(want.sel)]
        at += len(want.sel)
        n, = struct.unpack_from('<I', out, at)
        size = len(want.snapshots[0])
        self.snapshots = [out[at + 4 + i * size:at + 4 + (i + 1) * size] for i in range(n)]
        need(at + 4 + n * size == len(out) and not self.said, 'the output has another length')

    def complete(self, want, sms, prefill, what):
        """Stops the check unless the call ended well and left all its output. Only then is there something to compare."""
        need(not self.end, f'{what}: exit {self.end} {self.said[:300]}')
        need((self.status, self.kept) == (0, 1), f'{what}: status {self.status}, guards {self.kept}')
        need(self.launches == want.launches(sms, prefill), f'{what}: {self.launches}')
        need(len(self.snapshots) == len(want.snapshots), f'{what}: {len(self.snapshots)} groups')

    def right(self, want):
        need(not self.end, 'a stopped call has no output to compare')
        return self.sel == want.sel and self.snapshots == want.snapshots


def as_rust(want, a, b):
    """What the Rust test asserts of the two calls: equal selections, equal scratch, the count of scored words in the last group."""
    need(not a.end and not b.end, 'a stopped call has no output to compare')
    if a.sel != b.sel or a.snapshots[-1] != b.snapshots[-1]:
        return False
    start, rows, group = want.case
    last = (rows - 1) // group * group
    scores = array('I', a.snapshots[-1])
    for r in range(last, rows):
        visible, row = start + r + 1, scores[(r - last) * STRIDE:][:STRIDE]
        if STRIDE - row.count(UNSET) != (visible if TOPK < visible <= CAPACITY else 0):
            return False
    return True


def judge(name, plan, results):
    """One mistake's runs: how many stopped, how many completed, and in how many of those each comparison objects."""
    stops, compared = 0, []
    for (want, setting), (a, b) in zip(plan, results):
        what = f'{name}: {want.case}, {setting}'
        b.complete(want, setting[0], 0, f'{what}, step')
        need(name in BOTH or b.right(want), f'{what}: the step scan changed as well')
        if name == PAST and want.case == PAST_CASE:
            need(a.end == -signal.SIGSEGV, f'{what}: exit {a.end}, not SIGSEGV')
            stops += 1
        else:
            a.complete(want, setting[0], 1, f'{what}, prefill')
            compared.append((want, a, b))
    oracle = sum(not a.right(w) for w, a, _ in compared)
    rust = sum(not as_rust(*x) for x in compared)
    if name == PAST:
        need(stops == len(RUNS) and not oracle and not rust, f'{name}: {stops} stops, then {oracle} and {rust} mismatches')
    else:
        need(oracle, f'{name}: not found')
    need(name not in BOTH or not rust, f'{name}: the two scans differ')
    return stops, len(compared), oracle, rust


def play(program, want, setting, nan=0):
    sms, seed, order = setting
    return [Got(want, run(program, data=want.data(sms, seed, prefill, nan), order=order)) for prefill in (1, 0)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug')
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--nan', action='store_true')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    files = sources(args.sparkplug)
    print(f'{len(files) + 1} source hashes')
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(JOBS) as pool:
        tmp = Path(t)
        for path, text in files.items():
            (tmp / 'source' / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp / 'source' / path).write_text(text)

        def core(source):
            p = run(*compiler(tmp / 'source', args.sanitize), '-c', source, '-o', tmp / (source.stem + '.o'))
            need(p.returncode == 0, p.stderr.decode())
            return tmp / (source.stem + '.o')

        objects = list(pool.map(core, (CORE / 'api.cpp', CORE / 'cuda_emu.cpp', ADAPTER / 'runtime.cpp')))
        p = run('g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', HERE / 'oracle.cpp', '-o', tmp / 'oracle')
        need(p.returncode == 0, p.stderr.decode())
        edits = {}
        if args.mutate:
            edits = {**{n: (e, False) for n, e in FAULTS.items()}, PAST: (PAST_EDIT, False), **{n: (e, True) for n, e in BOTH.items()}}
        plain = pool.submit(build, tmp, 'plain', files, objects, sanitize=args.sanitize)
        builds = {n: pool.submit(build, tmp, f'fault{i}', files, objects, e, whole, args.sanitize) for i, (n, (e, whole)) in enumerate(edits.items())}
        program = plain.result()

        keys = make_keys(True)
        wants = [Want(c, keys, tmp / 'oracle') for c in CASES]
        checked = 0
        for want in wants:
            start, rows, _ = want.case
            for r in {0, rows // 2, rows - 1, max(0, min(rows - 1, CAPACITY - start - 1))}:
                for p in {0, 255, 256, 511, 512, 899, start + r}:
                    if p <= start + r and p < CAPACITY:
                        need(want.scores[r * CAPACITY + p] == by_rationals(keys, want.q, want.w, r, p), f'oracle: {want.case}, row {r}, position {p}')
                        checked += 1
        print(f'integer oracle: {checked} scores equal those by rationals')

        plan = [(w, s) for w in wants for s in RUNS]

        def exact(want, setting, nan=0):
            got = play(program, want, setting, nan)
            for prefill, g in zip((1, 0), got):
                what = f'{want.case}, {setting}, NaN {nan:#x}, {"prefill" if prefill else "step"}'
                g.complete(want, setting[0], prefill, what)
                need(g.right(want), f'{what}: sel {g.sel == want.sel}, scores {[a == b for a, b in zip(g.snapshots, want.snapshots)]}')
            need(as_rust(want, *got), f'{want.case}, {setting}: the assertions of the Rust test')

        list(pool.map(lambda x: exact(*x), plan))
        for want in wants:
            routes = [' '.join(dict.fromkeys(l[0] for l in want.launches(20, prefill))) for prefill in (1, 0)]
            print(f'start {want.case[0]}, {want.case[1]} rows in groups of {want.case[2]}: {len(want.snapshots)} groups, {want.scored} scores; '
                  f'prefill: {routes[0]}; step: {routes[1]}')
        print(f'{len(CASES)} cases x {len(RUNS)} schedules x 2 routes: the final sel, every word of the scratch after every group, launches, guards')

        for name, future in builds.items():
            faulty = future.result()
            results = list(pool.map(lambda x: play(faulty, *x), plan))
            stops, compared, oracle, rust = judge(name, plan, results)
            print(f"{name}: {stops} of {len(plan)} runs stop; of the {compared} that complete, the oracle objects to {oracle}, the Rust test's assertions to {rust}")

        if args.nan:
            keys = make_keys(False)
            codes = [i for i in range(len(keys)) if i % IKB < 128 and keys[i] & 127 == 127]
            records = sorted({i // IKB for i in codes})
            print(f"the test's own keys: {len(codes)} NaN codes in {len(records)} records: {records}")
            wants = [Want(c, keys, tmp / 'oracle') for c in CASES]
            stops = 0
            for want in wants:
                for prefill, g in zip((1, 0), play(program, want, RUNS[0])):
                    scans = want.scored > 0
                    need(g.end == (-signal.SIGABRT if scans else 0) and ('NaN in finite E4M3 pair' in g.said) == scans, f'{want.case}: exit {g.end} {g.said[:200]}')
                    if not scans:
                        g.complete(want, RUNS[0][0], prefill, f'{want.case}, NaN keys')
                        need(g.right(want), f'{want.case}, NaN keys: another output')
                    stops += scans
            print(f'without a rule the emulator stops {stops} of {2 * len(wants)} calls: NaN in finite E4M3 pair')
            rules = 0x7FFF, 0x7E00, 0xFE00, 0x7C01
            list(pool.map(lambda x: exact(*x), [(w, s, n) for w in wants for s in RUNS for n in rules]))
            print(f'with a test-local rule, NaN codes to {", ".join(f"{n:#x}" for n in rules)}: every byte as the oracle has it, a record with a NaN scoring +0')


if __name__ == '__main__':
    main()
