# SPDX-License-Identifier: Apache-2.0
"""K11's two scans on the Rust test's own keys, NaN codes included, under a named rule that is local to this file.

    python3 -IB tests/k11_scan_rows/nan_policy.py [--policy host-7fff [--mutate]] [--sanitize] SPARKPLUG_GIT_REPOSITORY

Without --policy only the default is checked: the emulator stops on a NaN code, whatever the schedule.

--policy host-7fff makes both NaN codes of E4M3, 0x7F and 0xFF, the FP16 NaN 0x7FFF. NVIDIA's host headers and Sparkplug's own
host build do that; what a device gives is not specified. The rule reaches the kernels through the last word of probe.cpp's
input, and no file of the emulator knows it. Then these must hold:
  - prefill and step leave the scores and selections of the integer oracle, as in check.py;
  - every NaN record that is scored has +0, in both routes: a head's sum is a NaN, and its maximum with 0 is 0;
  - a NaN code taken for a number or an infinity is found by the oracle.
--mutate adds check.py's mistakes in the kernel, on these keys.

A diagnostic, not a device result: the emulator makes every FP16 NaN the same FP32 NaN. It closes no test ID.
Exit 0: everything is as predicted. Exit 1: anything else."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
from pathlib import Path
import resource
import signal
import tempfile

spec = importlib.util.spec_from_file_location('k11_scan_rows_check', Path(__file__).resolve().parent / 'check.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
need, IKB, STRIDE = check.need, check.IKB, check.STRIDE

POLICIES = {'host-7fff': 0x7FFF}
KEYS_SHA256 = '8b857dc474b9e284106df40adae46afb5fe6412cc111031c8603598410ad61b0'
NANS = ((50, 51, 0xFF), (150, 59, 0xFF), (250, 49, 0x7F), (250, 67, 0xFF), (350, 57, 0x7F), (450, 65, 0x7F), (550, 73, 0x7F),
        (600, 124, 0x7F), (650, 58, 0x7F), (750, 66, 0x7F), (800, 56, 0xFF), (850, 74, 0x7F))  # record, dimension, code
WRONG = {'+480, the code read as a number': 0x5F80, '-480, the code read as a number': 0xDF80, 'a zero': 0x8000, 'an infinity': 0x7C00}


def zeros(want, got):
    """Scores of NaN records in what one call left: {record: how many}. Each has to be +0."""
    start, rows, group = want.case
    seen = dict.fromkeys(sorted({r for r, _, _ in NANS}), 0)
    for r in range(rows):
        visible = start + r + 1
        if check.TOPK < visible <= check.CAPACITY:
            row = array('I', got.snapshots[r // group])[r % group * STRIDE:][:visible]
            for p in seen:
                if p < visible:
                    need(row[p] == 0, f'{want.case}: row {r}, NaN record {p} scores {row[p]:#x}')
                    seen[p] += 1
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug')
    parser.add_argument('--policy', choices=POLICIES)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    if args.mutate and not args.policy:
        parser.error('--mutate needs --policy')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    files = check.sources(args.sparkplug)
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(check.JOBS) as pool:
        tmp = Path(t)
        for path, text in files.items():
            (tmp / 'source' / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp / 'source' / path).write_text(text)

        def core(source):
            p = check.run(*check.compiler(tmp / 'source', args.sanitize), '-c', source, '-o', tmp / (source.stem + '.o'))
            need(p.returncode == 0, p.stderr.decode())
            return tmp / (source.stem + '.o')

        objects = list(pool.map(core, (check.CORE / 'api.cpp', check.CORE / 'cuda_emu.cpp', check.ADAPTER / 'runtime.cpp')))
        p = check.run('g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', check.HERE / 'oracle.cpp', '-o', tmp / 'oracle')
        need(p.returncode == 0, p.stderr.decode())
        program = pool.submit(check.build, tmp, 'plain', files, objects, sanitize=args.sanitize).result()

        keys = check.make_keys(False)
        need(hashlib.sha256(keys).hexdigest() == KEYS_SHA256, 'the keys are not those of the Rust test')
        found = [(i // IKB, i % IKB, c) for i, c in enumerate(keys) if i % IKB < 128 and c & 127 == 127]
        need(found == list(NANS), f'NaN codes: {found}')
        records = {r for r, _, _ in found}
        print(f'{len(files) + 1} source hashes; {len(found)} NaN codes in {len(records)} of {check.CAPACITY} records: {sorted(records)}')
        wants = [check.Want(c, keys, tmp / 'oracle') for c in check.CASES]
        plan = [(w, s) for w in wants for s in check.RUNS]

        def strict(want, setting):
            for prefill, g in zip((1, 0), check.play(program, want, setting)):
                if want.scored:
                    need(g.end == -signal.SIGABRT and 'NaN in finite E4M3 pair' in g.said, f'{want.case}, {setting}: exit {g.end} {g.said[:200]}')
                else:
                    g.complete(want, setting[0], prefill, f'{want.case}, {setting}, no rule')
                    need(g.right(want), f'{want.case}, {setting}, no rule: another output')
            return 2 * bool(want.scored)

        stops = sum(pool.map(lambda x: strict(*x), plan))
        print(f'no rule: {stops} of {2 * len(plan)} calls stop with "NaN in finite E4M3 pair"; the other {2 * len(plan) - stops} scan no key')
        if not args.policy:
            return
        rule = POLICIES[args.policy]

        checked = 0
        for want in wants:  # the finite records around them, by the second calculation
            start, rows, _ = want.case
            for r in {0, rows - 1}:
                for p in {q for n in records for q in (n - 1, n + 1)}:
                    if p <= start + r and p < check.CAPACITY:
                        need(want.scores[r * check.CAPACITY + p] == check.by_rationals(keys, want.q, want.w, r, p), f'oracle: {want.case}, row {r}, position {p}')
                        checked += 1
        print(f'integer oracle: {checked} scores next to NaN records equal those by rationals')

        def exact(want, setting):
            got = check.play(program, want, setting, rule)
            for prefill, g in zip((1, 0), got):
                what = f'{want.case}, {setting}, {args.policy}, {"prefill" if prefill else "step"}'
                g.complete(want, setting[0], prefill, what)
                need(g.right(want), f'{what}: sel {g.sel == want.sel}, scores {[a == b for a, b in zip(g.snapshots, want.snapshots)]}')
            need(check.as_rust(want, *got), f'{want.case}, {setting}: the assertions of the Rust test')
            a, b = (zeros(want, g) for g in got)
            need(a == b, f'{want.case}, {setting}: the routes score other NaN records')
            return a

        seen = list(pool.map(lambda x: exact(*x), plan))
        need(all(s == seen[i // len(check.RUNS) * len(check.RUNS)] for i, s in enumerate(seen)), 'the schedules score other NaN records')
        once = {r: sum(s[r] for s in seen[::len(check.RUNS)]) for r in sorted(records)}
        need(all(once.values()), f'a NaN record is never scored: {once}')
        print(f'{args.policy}: {len(plan)} runs x 2 routes: the final sel, every word of the scratch after every group, launches, guards')
        print(f'{args.policy}: scores of NaN records per schedule and route, all +0: {once}, {sum(once.values())} of {sum(w.scored for w in wants)}')

        for name, value in WRONG.items():
            results = list(pool.map(lambda x: check.play(program, *x, value), plan))
            oracle = rust = 0
            for (want, setting), (a, b) in zip(plan, results):
                for prefill, g in ((1, a), (0, b)):
                    g.complete(want, setting[0], prefill, f'{name}: {want.case}, {setting}')
                    bad = not g.right(want)
                    need(bad == bool(want.scored), f'{name}: {want.case}, {setting}: {"" if bad else "not "}found')
                    oracle += bad
                rust += not check.as_rust(want, a, b)
            print(f"a NaN code as {name} ({value:#06x}): the oracle objects to {oracle} of {2 * len(plan)} calls, the Rust test's assertions to {rust} of {len(plan)} pairs")

        if not args.mutate:
            return
        edits = {**{n: (e, False) for n, e in check.FAULTS.items()}, check.PAST: (check.PAST_EDIT, False), **{n: (e, True) for n, e in check.BOTH.items()}}
        builds = {n: pool.submit(check.build, tmp, f'fault{i}', files, objects, e, whole, args.sanitize) for i, (n, (e, whole)) in enumerate(edits.items())}
        for name, future in builds.items():
            faulty = future.result()
            results = list(pool.map(lambda x: check.play(faulty, *x, rule), plan))
            stops, compared, oracle, rust = check.judge(name, plan, results)
            print(f"{name}: {stops} of {len(plan)} runs stop; of the {compared} that complete, the oracle objects to {oracle}, the Rust test's assertions to {rust}")


if __name__ == '__main__':
    main()
