# SPDX-License-Identifier: Apache-2.0
"""Replay libcu++'s six add.sat statements through tools/inline_ptx.py against GB10 gate job 2249."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMS = ('add.sat.s32', 'add.sat.u32', 'add.sat.s8x4', 'add.sat.u8x4', 'add.sat.s16x2', 'add.sat.u16x2')
GB10 = '64b765225621547879fc3a15a2302c20521e6fa00336ce87317c27aa1d5e213e'
PAIRS = 4096
# -DMUTANT: s32 runs as u32 and s8x4 as u8x4. Exact rows each changes, from the oracle below.
MUTANT_CHANGED = {'add.sat.s32': 1608, 'add.sat.s8x4': 2012}
REFUSED = ('add.sat.s16', 'add.sat.u64', 'add.sat.ftz.s32')


def need(condition, message):
    if not condition:
        sys.exit(message)


def clamp(total, bits, signed):
    lo, hi = (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)
    return min(max(total, lo), hi) & ((1 << bits) - 1)


def as_lane(word, bits, signed):
    word &= (1 << bits) - 1
    return word - (1 << bits) if signed and word >> (bits - 1) else word


def oracle(pairs, mutant=False):
    """cuda::std::saturating_add of the low 32, 8 or 16 bits: the exact sum clamped to the type."""
    columns = []
    for bits, signed in ((32, True), (32, False), (8, True), (8, False), (16, True), (16, False)):
        lane_signed = signed and not (mutant and bits in (32, 8))
        columns.append([clamp(as_lane(a, bits, lane_signed) + as_lane(b, bits, lane_signed), bits, lane_signed)
                        for a, b in pairs])
    return b''.join(struct.pack(f'<{len(c)}I', *c) for c in columns)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=180, **kw)


def replay(work, flags, library, mutant):
    raw, translated, report = (work / f for f in ('raw.ii', 'translated.ii', 'report.json'))
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX',
        *(['-DMUTANT'] if mutant else []), HERE / 'replay.cu', '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    run(work, *command)
    counts = dict.fromkeys(FORMS, 1)
    counts.update({'add.cc.u32': 1, 'addc.u32': 1})
    if mutant:
        counts = {'add.sat.u32': 2, 'add.sat.u8x4': 2, 'add.sat.s16x2': 1, 'add.sat.u16x2': 1, 'add.cc.u32': 1, 'addc.u32': 1}
    actual = json.loads(report.read_text())
    need(actual == {'lowered': counts, 'refused': {}}, actual)
    exe = work / 'replay'
    run(work, *flags, translated, library, '-o', exe)
    out = work / 'out.bin'
    run(work, exe, HERE / 'inputs.bin', out)
    if not mutant:
        text = raw.read_text()
        need('add.sat.s16x2' in text, 'cannot introduce an unsupported variant')
        for invalid in REFUSED:
            raw.write_text(text.replace('add.sat.s16x2', invalid))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=180)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}:' in refused.stderr, refused.stderr)
    return out.read_bytes(), (work / 'carry.bin').read_bytes()


def main():
    cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
             '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
             '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    for line in (HERE / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        need(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, f'{name} digest mismatch')
    gold = (HERE / 'gb10.out').read_bytes()
    need(hashlib.sha256(gold).hexdigest() == GB10 and len(gold) == 6 * 4 * PAIRS, 'GB10 capture mismatch')
    raw = (HERE / 'inputs.bin').read_bytes()
    pairs = list(struct.iter_unpack('<II', raw))
    need(len(pairs) == PAIRS, 'unexpected input count')
    need(oracle(pairs) == gold, 'GB10 capture differs from the exact clamped sum')
    with tempfile.TemporaryDirectory() as path:
        normal, carry = replay(Path(path), flags, library, False)
        mutant, _ = replay(Path(path), flags, library, True)
    expected_carry = b''.join(struct.pack('<II', (a + b) & 0xFFFFFFFF, (a + b) >> 32) for a, b in pairs)
    need(carry == expected_carry, 'add.cc/addc with immediate operands differs from the exact 33-bit sum')
    need(normal == gold, 'emulator differs from GB10: ' + str([FORMS[i // (4 * PAIRS)] for i in range(0, len(gold), 4)
                                                               if normal[i:i + 4] != gold[i:i + 4]][:3]))
    need(mutant == oracle(pairs, mutant=True), 'mutant differs from its own oracle')
    changed = {}
    for k, form in enumerate(FORMS):
        a = struct.unpack_from(f'<{PAIRS}I', normal, 4 * PAIRS * k)
        b = struct.unpack_from(f'<{PAIRS}I', mutant, 4 * PAIRS * k)
        changed[form] = sum(x != y for x, y in zip(a, b))
    print(json.dumps(changed))
    expected = {form: MUTANT_CHANGED.get(form, 0) for form in FORMS}
    need(changed == expected, f'seeded fault rows {changed}, expected {expected}')
    print(f'{len(FORMS)} add.sat forms match GB10 on all {PAIRS:,} pairs. Both seeded signedness faults were detected. '
          f'The immediate carry-out matches the exact sum on all {PAIRS:,} pairs.')


if __name__ == '__main__':
    main()
