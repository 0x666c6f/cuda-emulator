"""Exact chain verification through the unchanged K14 launcher (little-endian CPU)."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import FILES, PIN, ROOT, require  # shared pins only, no weight tests

MASK = 0xffffffff
WORDS = struct.Struct('<8I')
RESULT = 512 + WORDS.size


def case(name, samples, drafts, stops=(), *, ring=4, base=3, pos=5, flags=0,
         k=None, nstop=None, ops=2, scores=(), ids=(), counts=()):
    """Make one wire record and a separate expected image per the chain contract."""
    rows = len(samples)
    width = len(scores) // rows
    k = len(drafts) if k is None else k
    nstop = len(stops) if nstop is None else nstop
    tail = [0xabababab] * (8 - rows)
    # Poison stale outputs, confidence and padding. No pointers or draft records.
    ctl = bytearray([0x55] * 512)
    struct.pack_into('<QQII', ctl, 0, 0x1483, pos, rows, k)
    WORDS.pack_into(ctl, 24, 99, *drafts, *([MASK] * (7-len(drafts))))
    struct.pack_into('<fffIII', ctl, 88, 0., 1., 0., 0, 0, nstop)
    struct.pack_into('<16I', ctl, 112, *stops, *([samples[0]] * (16-len(stops))))
    struct.pack_into('<QI', ctl, 176, pos, base)
    struct.pack_into('<Q', ctl, 200, 0)
    struct.pack_into('<QfI', ctl, 240, 0, 0., 0)
    struct.pack_into('<I', ctl, 332, flags)
    WORDS.pack_into(ctl, 344, *counts, *([0] * (8-len(counts))))
    struct.pack_into('<7f', ctl, 484, *([0.75] * 7))
    payload = (struct.pack('<4I', ops, rows, ring, width) + ctl +
               WORDS.pack(*samples, *tail) + struct.pack(f'<{len(scores)}f', *scores) +
               struct.pack(f'<{len(ids)}I', *ids))

    # Finite, exactly representable scores. A scalar ordering ignores SIMD reduction order.
    if width:
        samples = []
        for r in range(rows):
            offset = r * width
            span = counts[r] if ids else width
            samples.append(min((-scores[offset+i], ids[offset+i] if ids else i)
                               for i in range(span))[1])
        if not ids:
            flags &= ~1

    # First disagreement bounds the path. Stop truncation changes emission only.
    limit = min(k, rows-1)
    accepted = next((i for i in range(limit) if samples[i] != drafts[i]), limit)
    path = samples[:accepted+1]
    stop_set = set(stops[:min(16, nstop)])
    hits = [i for i, token in enumerate(path) if token in stop_set]
    emitted = path[:min(hits)+1] if hits else path
    size = len(emitted)
    flags = (flags & 5) | (2 if hits else 0) | (4 if k >= rows else 0)
    newpos = (pos + size) % (1 << 64)
    newbase = ((base + size) & MASK) % max(1, ring)
    struct.pack_into('<Q', ctl, 8, newpos)
    struct.pack_into('<I', ctl, 24, emitted[-1])
    struct.pack_into('<QI', ctl, 176, newpos, newbase)
    struct.pack_into('<II', ctl, 256, size, accepted)
    WORDS.pack_into(ctl, 264, *emitted, *([0] * (8-size)))
    struct.pack_into('<IIQ', ctl, 328, size-1, flags, pos)
    struct.pack_into('<I', ctl, 380, base)
    ctl[484:] = bytes(28)
    return name, payload, ctl + WORDS.pack(*samples, *tail)


def vectors():
    # Cover every (rows, active drafts, accepted prefix, first stop or none).
    index = 0
    for rows in range(1, 9):
        tokens = [0, 8, 9, 0x80000000, 13, 30, 42, MASK][:rows]
        for k in range(rows):
            for prefix in range(k+1):
                drafts = tokens[:k]
                if prefix < k:
                    drafts[prefix] ^= 1
                for stop in range(-1, prefix+1):
                    ring = (0, 1, 3, 5, 17)[index % 5]
                    yield case(f'chain/{rows}/{k}/{prefix}/{stop}', tokens, drafts,
                               [] if stop < 0 else [tokens[stop]], ring=ring, base=max(0, ring-1),
                               flags=0x80 | (index % 8), pos=(1 << 40)+index)
                    index += 1
    yield case('k0', [77], [], pos=10)
    yield case('all', [8, 9, 4], [8, 9])
    yield case('early', [8, 9, 4], [8, 9], [9])
    yield case('repeat', [7, 7, 1, 2], [7, 7, 1], [1, 7, 7])
    yield case('outside', [1, 2, 3], [4, 2], [2, 3], ops=6)
    yield case('last-stop-slot', [1, 2, 3], [1, 2], [4]*15+[3])
    # Defined unsigned arithmetic and defensive bounds in the CUDA source only.
    yield case('k-equal', [8], [], k=1)
    yield case('k-huge', list(range(8)), list(range(7)), k=MASK)
    yield case('stop-clamp', [8, 9], [8], [5]*15+[9], nstop=MASK)
    yield case('wrap', [8, 9], [8], pos=(1 << 64)-1, ring=MASK, base=MASK-1)

    # No draft records. Discard out-of-count high scores and break ties by token id.
    for ops in (3, 7):
        yield case(f'candidate/{ops}', [99]*3, [8, 9], [9], flags=0x87, ops=ops,
                   scores=[5, 5, 90, 91, -3, -2, -2, 99, 0, 0, 0, 0],
                   ids=[17, 8, 3, 4, 0, 15, 9, 1, 13, 11, 4, 8], counts=[2, 3, 4])
        yield case(f'miss/{ops}', [99]*2, [9], [9], ops=ops,
                   scores=[0, 1, 8, 2], ids=[7, 6, 9, 4], counts=[2, 1])
    yield case('full', [99]*2, [1], [2], ops=3, flags=7, scores=[0, 5, 5, -4, 1, 2])
    wide = [-4]*4097
    wide[1025] = wide[-1] = -1
    yield case('split', [99], [], ops=3, flags=1, scores=wide)


def check(tmp, args):
    require(sys.byteorder == 'little', 'requires little-endian host')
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
        subprocess.run([*flags, '-c', source, '-o', obj], check=True)
        objects.append(obj)

    def test(records):
        binary = tmp/'verify'
        subprocess.run([*flags, HERE/'probe.cpp', *objects, '-Wl,--no-undefined', '-o', binary],
                       check=True)
        data = struct.pack('<I', len(records)) + b''.join(r[1] for r in records)
        output = subprocess.check_output([binary], input=data, timeout=120)
        require(len(output) == RESULT * len(records), 'unexpected output size')
        for i, (name, _, expected) in enumerate(records):
            actual = output[i*RESULT:(i+1)*RESULT]
            if actual != expected:
                j = next(j for j in range(RESULT) if actual[j] != expected[j])
                raise SystemExit(f'{name} offset {j}: got {actual[j]}, expected {expected[j]}')

    records = list(vectors())
    require(len({r[0] for r in records}) == len(records) == 466, 'case count drift')
    test(records)
    print('PASS 8 pins, 456 VERIFY, 4 CUDA boundaries, 6 greedy + VERIFY, 8 refusals', flush=True)
    if args.mutate:
        # A specific wrong word is required. Build failures, crashes or extra changes fail.
        source = tmp/'kernels/k14_sample.cu'
        clean = source.read_bytes()
        for name, occurrence, old, new, offset, wrong in [
            ('early', 0, b'n_acc = n_acc;', b'n_acc = commit;', 260, 1),
            ('candidate/7', 1, b'flags |= SPK_CTL_STOP_HIT;', b'flags |= 0u;', 332, 5),
            ('split', 0, b'f &= ~(uint32_t)SPK_CTL_SCREEN_OVERFLOW;', b'f |= 1u;', 332, 1),
        ]:
            require(clean.count(old) == (1 if name == 'split' else 2), 'mutation site drift')
            at = clean.index(old) if occurrence == 0 else clean.rindex(old)
            source.write_bytes(clean[:at] + new + clean[at+len(old):])
            _, payload, expected = next(r for r in records if r[0] == name)
            expected = expected.copy()
            require(struct.unpack_from('<I', expected, offset)[0] != wrong, 'inert mutant')
            struct.pack_into('<I', expected, offset, wrong)
            test([(name, payload, expected)])
            print(f'caught {name} at {offset} = {wrong}')
        source.write_bytes(clean)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--sanitize', action='store_true')
    parser.add_argument('--mutate', action='store_true')
    with tempfile.TemporaryDirectory() as work:
        check(Path(work), parser.parse_args())
