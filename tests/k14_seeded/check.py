"""Replay only three seeded sample.rs IDs through the unchanged K14 sample/verify launcher."""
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
    'sparkplug-core/src/sampled_drafts.rs': '0cd7458557766f13212be4c15606b424562b0a7501f1592b29bf61adfeb3d47f',
    'sparkplug-cuda/tests/sample.rs': 'ba6e8e3123fdaca58f0ec48295ad69fe54f60055dfa262f4da30b6d6e2873d3a',
    'sparkplug-core/src/backend.rs': '58c6ab6fd4e1c79a0a4b5a52091fb340815ac2690e8be19639db9fc88c0859b6',
    'sparkplug-core/src/numerics.rs': 'ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253',
    'sparkplug-core/src/sampler.rs': '51118ba8b23cc13b59c796308a5b812445e8e5019369cc14d3b8daf6dbd9bc9e',
    'sparkplug-core/src/reference/k14.rs': '678aeea82d44a899f67197b070940b9b4e959f68ddf3883e48319f8d053a519b',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, *, data=None, limit=30, status=0):
    args = list(map(str, argv))
    print(json.dumps(dict(argv=args, timeout_s=limit)), flush=True)
    p = subprocess.run(args, input=data, capture_output=True, timeout=limit)
    require(p.returncode == status, f'{args}: {p.returncode} {p.stderr[:1024]!r}')
    if status:
        require(b'short seeded input' in p.stderr and not p.stdout, 'unexpected refusal')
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
        ('backend', [(130, 135), (140, 140), (146, 148), (230, 319), (321, 322),
                     (347, 387), (426, 426), (428, 444)]),
        ('numerics', [(190, 215), (226, 258), (286, 288)]),
        ('sampler', [(20, 54), (103, 107), (160, 807), (846, 884)]),
        ('sampled_drafts', [(67, 214), (240, 307)]),
        ('sample', [(25, 58), (116, 145)]),
    ] for a, b in spans)
    definitions = definitions.replace('SmallVec<[usize; 8]> = SmallVec::from_slice(&[0])',
                                      'Vec<usize> = vec![0]')
    # Keep the test generators and aggregate assertions. The driver below
    # compares every launcher result to the Rust answer before the next call.
    definitions += ('fn candidates(tape: &mut Tape) {\n' + sample(262, 291) +
                    'tape.sample(&c); }}\n')
    definitions += ('fn full(tape: &mut Tape) {\n' + sample(203, 233) +
                    'let want = tape.sample(&c);\n' +
                    sample(243, 256).replace('got.0[r]', 'want.0[r]') +
                    'println!("drawn={drawn} most_kept={most_kept} accepted={accepted}"); }\n')
    definitions += ('fn drafts(tape: &mut Tape) {\n' + sample(374, 437) + """
        tape.sample(&c);
        let plain = tape.sample(&Case { ops: SPK_SV_SAMPLE, records: None, ..c.clone() }).0;
        let coupled = tape.sample(&Case { ops: SPK_SV_SAMPLE | SPK_SV_COUPLED, ..c.clone() }).0;
    """ + sample(447, 467) + """
        println!("kept_drafts={kept_drafts} other_tokens={other_tokens} changed={changed} coupled_rows={coupled_rows} plain_rows={plain_rows}");
    }
    """)
    Path('inputs.rs').write_text(definitions)
    Path('reference.rs').write_bytes((HERE/'reference.rs').read_bytes())
    print('inputs.rs', sha(Path('inputs.rs').read_bytes()))


def generate(repo, rustc):
    assemble(sources(repo))
    run([rustc, '--edition=2021', '-C', 'opt-level=2', '-C', 'codegen-units=1',
         '-Dwarnings', '-Adead_code', 'reference.rs', '-o', 'reference'])
    print('reference', sha(Path('reference').read_bytes()))
    print(run(['./reference'], limit=40).decode().strip())


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# Hash the full framed stream (inputs AND independent scalar outputs)
# before any emulator call. One case for drafts has three consecutive calls.
GROUPS = {
    'candidates': (120, '3280d745c8a5c451f0fa783e48d3bfd16db258997ad121d1209c280dafbd73d7'),
    'full': (260, '727ca57fd5a240f027cd08025002e43eedb97f5232b34d4fcda5988e63da2e92'),
    'drafts': (1200, 'c63f6572f313b90c735bd8025925b162def780d7435fadf48655e711a67950c7'),
}


def u32(data, off=0):
    return struct.unpack_from('<I', data, off)[0]


def records(name):
    with open(name, 'rb') as f:
        for index in range(GROUPS[name][0]):
            a, b = struct.unpack('<II', f.read(8))
            require(528 <= a <= 8389136 and 516 <= b <= 16777760, 'frame bound')
            x, y = f.read(a), f.read(b)
            ops, n, v, cap = struct.unpack_from('<4I', x)
            require(1 <= n <= 8 and len(x) == a and len(y) == b, 'frame size')
            if name == 'full':
                require(ops == (1 if index % 7 == 0 else 3) and cap == 0, 'full op')
                length, active = 528 + 4*n*v, n*v
            else:
                require(ops == (3 if name == 'candidates' else (7, 1, 5)[index % 3]), 'screen op')
                length = 544 + 8*n*cap + (57600 if ops & 4 else 0)
                active = sum(struct.unpack_from(f'<{n}I', x, 16+344))
            require(a == length and b == 4*n + 512 + (8*active if u32(x, 16+88) else 0), 'layout')
            yield index, x, y, n
        require(not f.read(1), 'extra records')


def match(want, got, label, n):
    require(len(want) == len(got), f'{label} short answer {len(got)}/{len(want)}')
    if want == got:
        return
    offset = next(i for i, (a, b) in enumerate(zip(want, got)) if a != b)
    kind = ('token' if offset < 4*n else 'weight' if offset >= 4*n+512 else
            'flags' if 332 <= offset-4*n < 336 else 'control')
    raise SystemExit(f'{label} {kind} byte {offset}: expected {want[offset]} got {got[offset]}')


def compare(name, order):
    # The probe receives no answer bytes. Stop before submitting another frame on a mismatch.
    count = GROUPS[name][0]
    os.environ['SPARKPLUG_EMU_BLOCK_ORDER'] = order
    print(json.dumps(dict(argv=['./probe'], group=name, order=order, count=count)))
    inputs, want, seen = (hashlib.sha256() for _ in range(3))
    tokens = weights = overflow = 0
    with subprocess.Popen(['./probe'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        p.stdin.write(struct.pack('<I', count))
        for i, x, y, n in records(name):
            label = f"{name} case={i//3 if name == 'drafts' else i} ops={u32(x)}"
            try:
                p.stdin.write(x)
                p.stdin.flush()
                got = p.stdout.read(len(y))
            except BrokenPipeError:
                raise SystemExit(label + ' probe stopped')
            match(y, got, label, n)
            tokens += n
            weights += (len(y) - 4*n - 512)//8
            overflow += u32(got, 4*n+332) & 1
            inputs.update(x)
            seen.update(got)
            want.update(y)
        p.stdin.close()
        require(not p.stdout.read(1) and p.wait() == 0, 'probe exit')
    print(json.dumps(dict(group=name, order=order, calls=count, tokens=tokens, weights=weights,
                          control_bytes=count*512, overflow_calls=overflow, inputs=inputs.hexdigest(),
                          scalar=want.hexdigest(), probe=seen.hexdigest())))


def witnesses():
    # Replace non-leading candidate draws by the top ranked token. Choose
    # a chain ending at row zero so this changes no emitted or control fields.
    for i, x, y, n in records('candidates'):
        if u32(y, 4*n+260) or not u32(x, 104):
            continue
        cap = u32(x, 12)
        wrong = bytearray(y)
        for r in range(1, n):
            count = u32(x, 360+4*r)
            ids = struct.unpack_from(f'<{count}I', x, 544+4*r*cap)
            lg = struct.unpack_from(f'<{count}f', x, 544+4*(n+r)*cap)
            struct.pack_into('<I', wrong, 4*r, ids[max(range(count), key=lg.__getitem__)])
        if wrong != y:
            yield 'candidates', i, x, y, wrong
            break
    for i, x, y, n in records('full'):
        if u32(y, 4*n+332) == 1:
            wrong = bytearray(y)
            struct.pack_into('<I', wrong, 4*n+332, 0)
            yield 'full', i, x, y, wrong
            break
    for i, x, y, n in records('drafts'):
        if i % 3 == 1:
            plain = y
        elif i % 3 == 2 and y != plain:
            require(y[4*n:] == plain[4*n:], 'coupled witness control')
            yield 'drafts', i//3, x, y, plain
            break


def negatives(build):
    _, x, y, n = next(r for r in records('candidates') if len(r[2]) > 4*r[3]+512)
    data = struct.pack('<I', 1) + x
    run(['./probe'], data=data[:-1], limit=5, status=-signal.SIGABRT)
    print('refused truncated input')
    for kind, at in [('token', 0), ('control', 4*n+511), ('flags', 4*n+332), ('weight', 4*n+512)]:
        wrong = bytearray(y)
        wrong[at] ^= 1
        try:
            match(y, wrong, 'injected', n)
        except SystemExit as exc:
            require(str(exc).startswith('injected '+kind+' byte '), str(exc))
            print(str(exc))
        else:
            raise SystemExit('missed '+kind)
    # Mutate only this private, disposable source copy after clean runs.
    path = Path('kernels/k14_sample.cu')
    src = path.read_text()
    for old, new in [
        ('if (!sample_row(lg, ids, n, row_parts, n_parts, d,',
         'Draw alt = d; if (ids && r) alt.temperature = 0; if (!sample_row(lg, ids, n, row_parts, n_parts, alt,'),
        ('ctl->flags_out = f | overflow | fault;', 'ctl->flags_out = f | fault;'),
        ('bool same = gen &&', 'bool same = false && gen &&'),
    ]:
        require(src.count(old) == 1, old)
        src = src.replace(old, new)
    path.write_text(src)
    build('mutant')
    cases = list(witnesses())
    require(len(cases) == 3, 'missing witness')
    for group, i, x, y, wrong in cases:
        got = run(['./mutant'], data=struct.pack('<I', 1)+x, limit=8)
        match(wrong, got, group, u32(x, 4))
        require(got != y, 'silent fault')
        print('predicted mutant', group, i, 'word index, clean, mutated',
              [(j//4, u32(y, j), u32(got, j)) for j in range(0, len(y), 4) if u32(y, j) != u32(got, j)])


def check(repo, rustc):
    generate(repo, rustc)
    for name, (_, expected) in GROUPS.items():
        require(digest(name) == expected, name+' tape changed')
        print(name, 'tape', expected)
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

    build('probe')
    for name in GROUPS:
        compare(name, 'ascending')
    # Only the full-logit pre-pass has more than one block.
    compare('full', 'seeded:23')
    os.environ['SPARKPLUG_EMU_BLOCK_ORDER'] = 'ascending'
    negatives(build)
    print('PASS synthetic CPU only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sparkplug', type=Path)
    parser.add_argument('--rustc', default='rustc')
    args = parser.parse_args()
    require(sys.byteorder == 'little', 'requires little endian')
    repo = args.sparkplug.resolve()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        print('cwd', tmp)
        os.chdir(tmp)
        check(repo, args.rustc)
