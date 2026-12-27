"""Run four sample.rs input families through the two unchanged K14 launchers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k14_weights.check import FILES, GATES, PIN, ROOT, require

RUST = {
    'sparkplug-cuda/tests/sample.rs': 'ba6e8e3123fdaca58f0ec48295ad69fe54f60055dfa262f4da30b6d6e2873d3a',
    'sparkplug-core/src/backend.rs': '58c6ab6fd4e1c79a0a4b5a52091fb340815ac2690e8be19639db9fc88c0859b6',
    'sparkplug-core/src/numerics.rs': 'ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253',
    'sparkplug-core/src/sampler.rs': '51118ba8b23cc13b59c796308a5b812445e8e5019369cc14d3b8daf6dbd9bc9e',
    'sparkplug-core/src/reference/k14.rs': '678aeea82d44a899f67197b070940b9b4e959f68ddf3883e48319f8d053a519b',
}


INPUTS = {
    'weights': 'df7c4fddc9c1d242cd315996c04530b8fdc3e5f8da97b01efe3577ad82d67773',
    'faults': 'de42cecab79316ffa35af24bd2b26397b030cacbd638e6944b90e3ef3ca2ed63',
    'overflow': 'e237df6916dea59ba2d9f1ab0e8ff67a9e57887825cbebb7434a294600b4e198',
    'greedy': 'b5bfabde91a6de7fa5c06b3389a83451efcb7bc39c8e9e84ed9b3e152c9edcee',
    'predicted faults': '6bfe16fee653aec34f07fe281768f1666dc64384bcadac784b79bd92e8b59bea',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, *, data=None, limit=30, status=0):
    args = list(map(str, argv))
    print(json.dumps(dict(argv=args, timeout_s=limit)), flush=True)
    p = subprocess.run(args, input=data, capture_output=True, timeout=limit)
    require(p.returncode == status, f'{args}: {p.returncode} {p.stderr[:1024]!r}')
    if status:
        require(b'short K14 input' in p.stderr and not p.stdout, 'unexpected refusal')
    else:
        require(not p.stderr, p.stderr[:1024])
    return p.stdout


def sources(repo):
    files = {'sparkplug-cuda/' + f: h for f, h in FILES.items()} | RUST
    rust = {}
    for path, digest in files.items():
        raw = run(['git', '--no-replace-objects', '-C', repo, 'show', f'{PIN}:crates/{path}'], limit=5)
        require(sha(raw) == digest, f'pin mismatch {path}')
        if path in RUST:
            rust[Path(path).stem] = raw.decode().splitlines(keepends=True)
        else:
            local = Path(path).relative_to('sparkplug-cuda')
            local.parent.mkdir(exist_ok=True)
            local.write_bytes(raw)
    return rust


def assemble(rust):
    # All line spans are inclusive at PIN. Use the original generators (including
    # every RNG call) and scalar functions. Use Vec for the verification path.
    def take(name, start, end):
        return ''.join(rust[name][start-1:end])

    def sample(a, b):
        return take('sample', a, b)

    definitions = ''.join(take(name, a, b) for name, spans in [
        ('backend', [(130, 131), (140, 140), (146, 148), (230, 319), (321, 322),
                     (347, 387), (426, 426), (428, 444)]),
        ('numerics', [(190, 215), (226, 258), (286, 288)]),
        ('sampler', [(103, 107), (160, 227), (256, 266), (846, 884)]),
        ('sample', [(25, 58)]),
    ] for a, b in spans)
    definitions = definitions.replace('SmallVec<[usize; 8]> = SmallVec::from_slice(&[0])',
                                      'Vec<usize> = vec![0]')
    builders = {
        'weights': [sample(150, 167), 'tape.weights(&logits, t, best); }', sample(188, 188),
                    'tape.weights(&xs, 1.0, 0.0);'],
        'faults': [sample(346, 349), 'let (sampled, after) = tape.sample(c, true);',
                   sample(351, 356), 'let (sampled, after) = tape.sample(c, false);', sample(358, 358)],
        'overflow': [sample(301, 310), 'let got = tape.sample(flat, false);', sample(314, 322),
                     'let got = tape.sample(c, false);', sample(326, 335),
                     'let got = tape.sample(c, false);', sample(339, 340)],
        'greedy': [sample(477, 513), 'let got = tape.sample(c.clone(), false);', sample(517, 521)],
    }
    for name, chunks in builders.items():
        definitions += f'fn make_{name}(tape: &mut Tape) {{\n' + '\n'.join(chunks) + '\n}\n'
    Path('inputs.rs').write_text(definitions)
    Path('reference.rs').write_bytes((HERE/'reference.rs').read_bytes())
    print('inputs.rs', sha(Path('inputs.rs').read_bytes()))


def records():
    # Bound and check the whole ordered tape independently of the generated Rust.
    expected = [(0, 1 << 20, *struct.unpack('<II', struct.pack('<ff', t, best)))
                for t, best in [(1, 17.5), (.6, 3.3125), (.05, -2), (.31, 40), (1, 0)]]
    expected += [(0, 6, 0x3f800000, 0)] + [(3, 1, 4, 0)] * 7
    expected += [(3, 2, 5000, 0)] + [(1, 1, 3000, 0)] * 2 + [(3, 1, 64, c) for c in (16, 17, 0)]
    expected += [(1, 1 + i % 3, v, 0) for v in (4096, 8193, 65536, 196609, 262144, 262145)
                 for i in range(6)]
    with open('input', 'rb') as inputs, open('answer', 'rb') as answers:
        for i, (op, n, v, cap) in enumerate(expected):
            size = 16 + (512 + 4*n*v if op else 4*n)
            length = 512 + 4*n if op else 8*n
            data, answer = inputs.read(size), answers.read(length)
            require(len(data) == size and len(answer) == length and
                    struct.unpack_from('<4I', data) == expected[i], f'bad record {i}')
            yield data, answer
        require(not inputs.read(1) and not answers.read(1), 'extra records')


def compare(exe, name, rows):
    data = b''.join(x for x, _ in rows)
    require(sha(data) == INPUTS[name], f'{name} input stream changed')
    want = b''.join(y for _, y in rows)
    got = run([exe], data=struct.pack('<I', len(rows)) + data, limit=60)
    require(len(got) == len(want), f'{name} output length')
    if got != want:
        first = next(i for i, (x, y) in enumerate(zip(got, want)) if x != y)
        raise SystemExit(f'{name} byte {first}: {got[first]} expected {want[first]}')
    if name in ('faults', 'overflow', 'greedy'):
        offset, summary = 0, []
        for x, y in rows:
            n = struct.unpack_from('<I', x, 4)[0]
            tokens = struct.unpack_from(f'<{n}I', got, offset)
            flags = struct.unpack_from('<I', got, offset + 4*n + 332)[0]
            summary.append((tokens, flags))
            offset += len(y)
        print(name, 'tokens/flags', json.dumps(summary))
    print(json.dumps(dict(group=name, calls=len(rows), input_sha256=INPUTS[name],
                          scalar_sha256=sha(want), probe_sha256=sha(got), output_bytes=len(got))))


def mutate():
    # Four disjoint faults in a single rebuild. Each witness reaches only its target.
    for file, old, new in [
        ('sampler_math.cuh', 'x < -745.1332191019412', 'x < -744.0'),
        ('k14_sample.cu', 'fault = SPK_CTL_NUMERIC_FAULT;\n      d.temperature = 0.0f;',
         'fault = 0;\n      d.temperature = 0.0f;'),
        ('k14_sample.cu', '!cand_ids && cap != 0u && cap <', 'false && cap != 0u && cap <'),
        ('argmax.cuh', 'isnan(first.v) || all.id', 'all.id'),
    ]:
        path = Path('kernels')/file
        src = path.read_text()
        require(src.count(old) == 1, old)
        path.write_text(src.replace(old, new))


def counterexamples(rows):
    for index in (5, 6, 16, 28):
        x, y = rows[index]
        wrong = bytearray(y)
        if index == 5:  # -744.5, smallest subnormal to zero
            require(struct.unpack_from('<Q', y, 32)[0] == 1, 'subnormal witness')
            struct.pack_into('<Q', wrong, 32, 0)
        elif index == 6:  # invalid temperature, numeric fault disappears
            require(struct.unpack_from('<I', y, 336)[0] == 4, 'fault witness')
            struct.pack_into('<I', wrong, 336, 0)
        elif index == 16:  # cap 16 ignored, same draw as cap 0
            require(struct.unpack_from('<I', y, 336)[0] == 1, 'overflow witness')
            wrong = rows[18][1]
            require(struct.unpack_from('<I', wrong)[0] == 7, 'cap witness')
        else:  # first NaN ignored, the unique 9 wins instead
            scores = struct.unpack_from('<8193f', x, 528)
            require(scores[0] != scores[0] and scores.count(9.) == 1, 'NaN witness')
            struct.pack_into('<I', wrong, 0, scores.index(9.))
        require(wrong != y, 'silent mutation')
        print('predicted change', index, [(i, a, b) for i, (a, b) in enumerate(zip(y, wrong)) if a != b])
        yield x, wrong


def check(repo, rustc, mutations):
    assemble(sources(repo))
    run([rustc, '--edition=2021', '-C', 'opt-level=2', '-C', 'codegen-units=1',
         '-Dwarnings', '-Adead_code', 'reference.rs', '-o', 'reference'])
    run(['./reference'], limit=15)
    rows = list(records())
    core, adapter = ROOT/'emu', ROOT/'adapters/sparkplug'
    flags = ['g++', '-std=c++17', '-O2', '-fno-fast-math', '-ffp-contract=off',
             '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-I', adapter, '-I', core, '-I', core/'include', '-I', 'kernels', '-I', 'include', '-I', 'shim']
    objects = []
    for src in (core/'api.cpp', core/'cuda_emu.cpp', adapter/'runtime.cpp'):
        obj = src.stem + '.o'
        run([*flags, '-c', src, '-o', obj])
        objects.append(obj)

    def build(name):
        run([*flags, *['-DSPARKPLUG_EMU_' + k for k in GATES], HERE/'probe.cpp',
             *objects, '-Wl,--no-undefined', '-o', name])
        print(name, sha(Path(name).read_bytes()))
        return './' + name

    print('reference', sha(Path('reference').read_bytes()))
    probe = build('probe')
    for name, start, end in [('weights', 0, 6), ('faults', 6, 13), ('overflow', 13, 19), ('greedy', 19, 55)]:
        compare(probe, name, rows[start:end])
    run([probe], data=struct.pack('<I', 1) + rows[5][0][:-1], limit=5, status=-signal.SIGABRT)
    print('short input refused')
    if mutations:
        mutate()
        compare(build('mutant'), 'predicted faults', list(counterexamples(rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--rustc', default='rustc')
    parser.add_argument('--mutate', action='store_true')
    args = parser.parse_args()
    require(sys.byteorder == 'little', 'requires little endian')
    repo = args.sparkplug.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        print('cwd', tmp)
        os.chdir(tmp)
        check(repo, args.rustc, args.mutate)
