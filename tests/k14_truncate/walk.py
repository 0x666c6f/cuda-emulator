"""Probe top-k, nucleus truncation and inverse-CDF boundaries in the pinned K14."""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
import hashlib
from pathlib import Path
import random
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import FILES, GATES, PIN, ROOT, oracle, require, run

rn, bits, value = oracle.rn, oracle.bits, oracle.value


def walk(ranked, k, p, seed, pos):
    """Integer-ratio reference for sampler.rs walk. Save each sequential RN64 prefix."""
    prefix = []
    total = Q(0)
    for _, w in ranked[:k or None]:
        total = rn(total + w)
        prefix.append(total)
    last = bisect_left(prefix, rn(p * total)) if p < 1 else len(prefix) - 1
    z = prefix[last]
    u = Q(oracle.philox(seed, pos, 0)[0] >> 8, 1 << 24)
    chosen = min(last, bisect_right(prefix, rn(u*z), 0, last+1))
    return last+1, bits(z), ranked[chosen][0]


def rank(pairs):
    """Separate scalar sort and filter, with the #83 rational polynomial oracle."""
    ordered = sorted(pairs, key=lambda x: (-x[1], x[0]))
    scaled = [(i, rn(x / Q(3, 4), 24)) for i, x in ordered]
    weights = [(i, value(oracle.exp_bits(rn(x - scaled[0][1], 24)))) for i, x in scaled]
    return [(i, w) for i, w in weights if w >= Q(1, 8)]


def record(route, pairs, k, p, seed=0, pos=1):
    precision = 32 if route else 64
    pp = bits(p, 32)
    words = [(i, bits(w, precision)) for i, w in pairs]
    row = [(i, value(w, precision)) for i, w in words]
    ranked = rank(row) if route else row
    count, z, token = walk(ranked, k, value(pp, 32), seed, pos)
    payload = f'{route} {len(row)} {k} {pp:x} {seed} {pos} ' + ' '.join(
        f'{i} {w:x}' for i, w in words)
    return payload, str(token) if route else f'{count} {z:016x} {token}'


def vectors():
    # Synthetic ranked lists exercise the scalar helpers independently of weight generation.
    def direct(ws, k, p, seed=0, pos=1):
        return record(0, list(enumerate(ws, 10)), k, p, seed, pos)

    cases = {'inclusive': direct([1, 1, 1, 1], 0, 0.5),
             'strict': direct([1, float.fromhex('0x1.f3d03f2c49f17p-2')], 0, 1, 1),
             'product-tie': direct([1, float.fromhex('0x1.5555555555558p-2')], 0, 0.75),
             'order': direct([1, 2**-5, 2**-5 - 2**-53, 2**-5 - 2**-53], 0, 1)}
    require(cases['inclusive'][1] == '2 4000000000000000 11', 'inclusive anchor')
    require(cases['strict'][1] == '2 3ff7cf40fcb127c6 11', 'strict anchor')
    require(cases['product-tie'][1] == '1 3ff0000000000000 10', 'product anchor')
    require(cases['order'][1] == '4 3ff1800000000000 13', 'sum anchor')
    for delta in (-1, 0, 1):
        p = value(bits(0.75, 32) + delta, 32)
        for k in (0, 1, 2, 3, 4, 5, 0xffffffff):
            cases[f'neighbor/{delta}/{k}'] = direct([1, 0.5, 0.25, 0.25], k, p)
    rng = random.Random(0x1484)
    for j in range(48):
        ws = sorted([1]+[rng.randint(1 << 46, 1 << 52) / (1 << 52)
                          for _ in range(j+1)], reverse=True)
        cases[f'prefix/{j}'] = direct(ws, j % 9, rng.randint(1, 1024)/1024,
                                      rng.getrandbits(64), 1+rng.getrandbits(56))
    # No draft records. Both SAMPLE routes must respect the same ranked prefix.
    rows = [[(7, 1), (3, 1), (9, 1), (5, 1), (2, -2)],
            [(14, -1), (10, 0.5), (9, 0), (1, -8), (2, 0), (8, -0.5), (4, -1.25)]]
    for route in (1, 2):
        for j, pairs in enumerate(rows):
            for seed in (0, 1, 3, 0xfedcba9876543210):
                for k, p in ((2, 0.75), (3, 0.5), (0, 0.75), (3, 1)):
                    cases[f'launch/{route}/{j}/{seed}/{k}/{p}'] = record(route, pairs, k, p, seed)
    return cases


def check(args, tmp):
    for name, digest in FILES.items():
        raw = subprocess.check_output(['git', '--no-replace-objects', '-C', args.sparkplug,
                                       'show', f'{PIN}:crates/sparkplug-cuda/{name}'])
        require(hashlib.sha256(raw).hexdigest() == digest, f'pin mismatch {name}')
        (tmp/name).parent.mkdir(exist_ok=True)
        (tmp/name).write_bytes(raw)
    adapter, core = ROOT/'adapters/sparkplug', ROOT/'emu'
    flags = ['g++', '-std=c++17', '-O2', '-fno-fast-math', '-ffp-contract=off',
             '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-I', adapter, '-I', core, '-I', core/'include', '-I', tmp/'kernels',
             '-I', tmp/'include', '-I', tmp/'shim']
    if args.sanitize:
        flags.extend(['-fsanitize=undefined', '-fno-sanitize-recover=all'])
    objects = []
    for source in (core/'api.cpp', core/'cuda_emu.cpp', adapter/'runtime.cpp'):
        obj = tmp/(source.stem+'.o')
        run(*flags, '-c', source, '-o', obj)
        objects.append(obj)
    exe = tmp/'walk'

    def test(records):
        run(*flags, *['-DSPARKPLUG_EMU_'+s for s in GATES], HERE/'probe.cpp',
            *objects, '-Wl,--no-undefined', '-o', exe)
        data = str(len(records))+'\n'+''.join(line+'\n' for line, _ in records.values())
        result = run(exe, data=data)
        got = result.stdout.splitlines()
        require(len(got) == len(records) and not result.stderr, 'unexpected probe output')
        for (name, (_, expected)), actual in zip(records.items(), got):
            require(actual == expected, f'{name}: expected {expected}, got {actual}')

    cases = vectors()
    require(len(cases) == 137, 'case count drift')
    test(cases)
    print('PASS 8 pins, 73 helper triples, 32 SAMPLE and 32 SAMPLE+COUPLED candidate tokens')
    for word in ('7ff0000000000000', '7ff8000000000031'):
        bad = run(exe, data=f'1\n0 2 0 3f000000 0 1 10 3ff0000000000000 11 {word}\n',
                  status=-signal.SIGABRT)
        require('double RN requires finite operands' in bad.stderr and not bad.stdout, bad.stderr)
    print('PASS 2 nonfinite sum refusals')
    if not args.mutate:
        return
    path = tmp/'kernels/k14_sample.cu'
    original = path.read_bytes()
    for name, old, new, last, wrong in [
        ('inclusive', b'cum >= bound', b'cum > bound', True, '3 4008000000000000 12'),
        ('strict', b'if (u < cum) {', b'if (u <= cum) {', True, '2 3ff7cf40fcb127c6 10'),
        ('order', b'z = __dadd_rn(z, sw[i]);', b'z = __dadd_rn(z, sw[keep-1-i]);',
         True, '4 3ff17fffffffffff 13'),
        ('launch/1/0/0/2/0.75', b'keep = d.top_k;', b'keep = kept;', False, '7'),
    ]:
        require(original.count(old) == (4 if name == 'order' else 2), 'mutation site drift')
        at = original.rindex(old) if last else original.index(old)
        line, good = cases[name]
        require(wrong != good, 'inert mutation')
        try:
            path.write_bytes(original[:at] + new + original[at+len(old):])
            test({name: (line, wrong)})
            print(f'caught {name}: {good} -> {wrong}')
        finally:
            path.write_bytes(original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--mutate', action='store_true')
    parser.add_argument('--sanitize', action='store_true')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as work:
        check(parser.parse_args(), Path(work))
