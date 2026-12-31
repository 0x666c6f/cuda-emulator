# SPDX-License-Identifier: Apache-2.0
"""Match GB10 results for 165 generic-address relaxed operators."""
import hashlib
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'tools')]
import faults
import generate
import inline_ptx as ptx
import trace

SOURCES = {
    'history.cu': 'ed45d9bb257d66a0958b6c98861e0d7257f81d85b03d76ff4546783eb3ae2ce3',
    'relaxed.cu': '951d98138047a19be6cde261ce5e2b87eaf80dc577d2d29b555b771895337b87',
    'words.h': '468d8f6b343373f3e02001a5611e4e5c51f08f65490903b4e4fdd8905007e0cf',
    'generate.py': '7469e70c29ac93fd4559c5670733e600013c27464df9f451883eecdebcd30402',
}
CLAUSES = ('f616dbf2627506eef650fb22af491e6531da888459a4727420297088620bbed9',
           '0e9fb3adbe7338878fecfd7ed0ecf34cfec26c9ccdd484098d318b860dbd9ee3')
GB10 = {
    'relaxed.in': '498e625ffd5ce3d556bcc0fa391c7ee68e80d456b96060f71a2a3c0fc592a9bc',
    'guards.out': '8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90',
    'relaxed.out': 'c0c032f175d6a1ce7ef8c8d7328ba309bd508b185325396aa90335aff8430e26',
}
LOW_BOTH = '82af026554c25e3f21c6976617e7f081206e2501005a57a860ad964f7b399941'
TURNS = {
    'turns.out': '7e581fa3132873aa08256e0376bf0b91259a303895d4832204995ee68e679edb',
    'permuted.out': '91ac31f691a61a04aab4c6f0dbbf5b3ec7dd9d87dac9a2217526555adef470c1',
}
HISTORY = '1ae770bb73a6115b9e8f0c093c1d6b155f261835dde7dea6241efce0defd41a8'
RACES = ['-DCUDA_EMU_SHARED_RACES', '-fno-lto', '-fsanitize=thread', '--param=tsan-distinguish-volatile=1',
         '-fno-builtin-memcpy', '-fno-builtin-memmove', '-fno-builtin-memset']


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def unstable_rows(folder):
    # On a shared add with two distinct NaN results the GPU may return
    # either quiet operand. Reconstruct both complete unmodified GPU
    # captures, then run each divergent case as a required refusal.
    data = (folder / 'relaxed.in').read_bytes()
    answers = bytearray((folder / 'relaxed.out').read_bytes())
    need(len(answers) == 229113856 and len(data) == 6291456, 'invalid trial length')
    rows = []
    quiet = 1 << 51
    for i, words in enumerate(struct.iter_unpack('<12Q', data)):
        x, y = words[6], words[8]
        if min(x & ((1 << 63) - 1), y & ((1 << 63) - 1)) <= 0x7ff0000000000000 or x | quiet == y | quiet:
            continue
        rows.append((i, x, y))
        for scope in range(4):
            offset = (2 * i + 1) * 1748 + scope * 436 + 220
            need(struct.unpack_from('<QQ', answers, offset) == (x, x | quiet), (i, scope))
            need(struct.unpack_from('<QQ', answers, offset - 1748) == (x, y), (i, scope, 'global'))
            struct.pack_into('<Q', answers, offset + 8, y | quiet)
    need(len(rows) == 37 and hashlib.sha256(answers).hexdigest() == LOW_BOTH, 'other shared payload')
    print('both GB10 assembly outcomes reconstructed, 148 payload differences')
    return rows


def check(folder, cxx, lib, opt, races, toolkit=None):
    flags = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init',
             '-ffp-contract=off', '-pthread', '-DCUDA_EMU_CORE_TYPES_ONLY', '-I', folder,
             '-I', ROOT / 'emu', '-I', ROOT / 'emu/include', '-O' + opt]

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=folder, timeout=180)

    def build(src, strict=True, *extra):
        instrument = '-DCUDA_EMU_SHARED_RACES' in extra
        options = RACES if instrument else extra
        raw = folder / 'task.ii'
        run(cxx, *flags, *options, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', src, '-o', raw)
        text, report = ptx.translate(raw.read_text(), strict=strict)
        if strict:
            need(not report['refused'], report)
        else:
            need(sum(report['refused'].values()) == 1 and 'atom.add.release.acquire.gpu.u32' in text, report)
        if src.name == 'relaxed.cu':
            ops = {k: v for k, v in report['lowered'].items() if '.relaxed.' in k}
            need(ops == dict.fromkeys(generate.names(), 1) and len(ops) == 165, ops)
        elif src.name == 'history.cu':
            need(sum(report['lowered'].values()) == 21, report)
        raw.write_text(text)
        run(cxx, *flags, *options, '-c', raw, '-o', 'task.o')
        run(cxx, '-pthread', 'task.o', *([races] if instrument else []), lib, '-latomic', '-o', 'execute')
        return folder / 'execute'

    for name, value in SOURCES.items():
        need(digest(HERE / name) == value, 'different source ' + name)
    run(cxx, '-std=c++17', '-O3', HERE / 'oracle.cpp', '-o', 'reference')
    for headers in ([None, generate.extract(Path(toolkit))] if toolkit else [None]):
        generate.generate(folder, headers)
        need(digest(folder / 'run.inc') == CLAUSES[int(bool(headers))], 'different CUDA bindings')
        binary = build(HERE / 'relaxed.cu')
        run(binary)
        for name, expected in GB10.items():
            need(digest(folder / name) == expected, name)
        run(folder / 'reference')
        if not headers:
            unstable = unstable_rows(folder)
            # With both NaNs kept, the emulator gives the GB10 capture at the default ptxas level
            # (the same bytes as relaxed.out), and differs from the -Xptxas=-O0 capture in the 148 fields.
            run(binary, 'all')
            both = digest(folder / 'relaxed.out')
            need(both == GB10['relaxed.out'] != LOW_BOTH, 'two-NaN shared sums')
    print('all 165 clauses on global and shared words matched GB10')
    # Change one high CAS bit on the shared path. Both the digest and
    # independent reference must notice the bad old value.
    path = folder / 'relaxed.out'
    with path.open('r+b') as out:
        offset = 1748 + 124 + 15
        out.seek(offset)
        b = out.read(1)
        out.seek(offset)
        out.write(bytes([b[0] ^ 64]))
        out.flush()
        need(digest(path) != GB10['relaxed.out'], 'missing error')
        test = subprocess.run([folder / 'reference'], cwd=folder, timeout=180, capture_output=True, text=True)
        need(test.returncode == 1 and 'atom.cas.relaxed.cta.b128 global 0 shared 1' in test.stdout and
             'Wrong instructions 1\n' in test.stdout, test)
        out.seek(offset)
        out.write(b)
    need(digest(path) == GB10['relaxed.out'], 'incorrect recovery')
    run(build(HERE / 'history.cu'))
    for i, name in enumerate(('concurrent.out', 'turns.out', 'permuted.out')):
        raw, witness = trace.check(folder / name, i)
        need(witness == HISTORY and (i == 0 or raw == TURNS[name]), name)
    trace.controls(folder / 'turns.out')
    faults.run(folder, build, unstable)


if __name__ == '__main__':
    compiler, sim, level, race, *more = sys.argv[1:]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    faults.refuses(ptx)
    with tempfile.TemporaryDirectory(prefix='ptx-relaxed-') as name:
        check(Path(name), compiler, Path(sim).resolve(), level, Path(race).resolve(), *more)
