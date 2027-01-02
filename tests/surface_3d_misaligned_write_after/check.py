#!/usr/bin/env python3
"""The ten 3D in-bounds misaligned-X accesses of probe.cu and the memory after each, from a relocated install, against
GB10 jobs 3627 and 3629 (gb10_results.txt).

On the GB10, the probe's parent process owned the memory and compared every byte of it after each case process ended.
From that capture:
- The expected memory after each case is the GB10 seed words plus the bytes that the GB10 saw change, placed by the
  texel layout that the capture gives.
- A case that the GB10 ended with an error (716, cudaErrorMisalignedAddress) must stop with "misaligned surface byte
  offset". A case that succeeded must exit 0, and a read must give the GB10's value.
- The 18 words after the case must equal the GB10 words, and the 16-byte guards must be intact (the GB10 guards were).
Control: the memory of an emulator that stores nothing (the seed) must differ from the GB10 memory after the misaligned
writes, so the comparison catches the earlier no-store behaviour.
check.py BUILD-DIR [CONFIG]"""
from pathlib import Path
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PREFIX, SUFFIX = b'\xe5' * 16, b'\x5e' * 16
CASES = ('misaligned_write_explicit', 'misaligned_write_default', 'misaligned_read_ptr_explicit',
         'misaligned_read_ptr_default', 'misaligned_read_val_explicit', 'misaligned_read_val_default',
         'misaligned_clamp_write', 'misaligned_zero_read', 'aligned_control_write', 'aligned_control_read')
WRITES = ('misaligned_write_explicit', 'misaligned_write_default', 'misaligned_clamp_write')


def gb10():
    lines = (ROOT / 'gb10_results.txt').read_text().splitlines()
    kv = lambda line: dict(t.split('=', 1) for t in line.split() if '=' in t)
    seed = [int(w, 16) for w in next(l for l in lines if l.startswith('seed payload=')).split('=', 1)[1].split(',')]
    if seed != [0xB9000000 | (z << 16) | (y << 8) | x for z in range(3) for y in range(2) for x in range(3)]:
        raise SystemExit('GB10 seed differs from the fixture words')
    layout = {int(t.split('@')[1]): int(t.split('@')[0]) for t in next(l for l in lines if l.startswith('layout:')).split()[1:]}
    if sorted(layout.values()) != list(range(18)) or 'path=external_memory' not in '\n'.join(lines):
        raise SystemExit('GB10 layout incomplete')
    runs = {kv(l)['case']: kv(l) for l in lines if l.startswith('case=')}
    want = {}
    for line in (l for l in lines if l.startswith('observe ')):
        o = kv(line)
        if (o['seed_exit'], o['guards_before'], o['guards_after']) != ('0', '1', '1'):
            raise SystemExit(f"GB10 {o['case']}: seed or guards not clean")
        words = list(seed)
        if o['bytes_changed'] != '0':
            at = int(o['first_changed_window_offset'])
            pairs = line.split('bytes=', 1)[1].split()[:4]
            if o['bytes_changed'] != '4' or at not in layout or any(p.split('>')[0] != f'{b:02x}' for p, b in zip(pairs, struct.pack('<I', seed[layout[at]]))):
                raise SystemExit(f"GB10 {o['case']}: change is not one whole texel")
            words[layout[at]] = struct.unpack('<I', bytes(int(p.split('>')[1], 16) for p in pairs))[0]
        want[o['case']] = (runs[o['case']]['sync_err'], runs[o['case']].get('out'), struct.pack('<18I', *words))
    if sorted(want) != sorted(CASES):
        raise SystemExit('GB10 cases missing')
    return struct.pack('<18I', *seed), want


def consumer(build, config, work):
    staged, prefix, out = work / 'staged', work / 'relocated', work / 'consumer-build'
    subprocess.run(['cmake', '--install', str(build), '--prefix', str(staged)] + (['--config', config] if config else []), check=True, capture_output=True)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    subprocess.run(['cmake', '-S', str(ROOT / 'consumer'), '-B', str(out), f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'], check=True, capture_output=True)
    subprocess.run(['cmake', '--build', str(out)], check=True, capture_output=True)
    return out / 'surface_3d_misaligned_write_after_consumer'


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash reporter for the expected stops
    seed, want = gb10()
    for case in WRITES:
        if want[case][2] == seed:
            raise SystemExit(f'control: the GB10 memory after {case} equals the seed, so a no-store emulator would pass')
    with tempfile.TemporaryDirectory(prefix='surface_3d_misaligned_write_after_') as tmp:
        work = Path(tmp)
        exe, path = consumer(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else '', work), work / 'memory.bin'
        for i, case in enumerate(CASES):
            err, out, words = want[case]
            path.write_bytes(PREFIX + seed + SUFFIX)
            done = subprocess.run([str(exe), str(path), str(i)], capture_output=True, text=True)
            after = path.read_bytes()
            if err == '716':
                if done.returncode != -signal.SIGABRT or 'misaligned surface byte offset' not in done.stderr:
                    raise SystemExit(f'{case}: GB10 716, emulator exit {done.returncode}')
            elif err != '0' or done.returncode or (out and f'out={out}' not in done.stdout):
                raise SystemExit(f'{case}: GB10 {err} out={out}, emulator exit {done.returncode} {done.stdout.strip()}')
            if after[:16] != PREFIX or after[-16:] != SUFFIX:
                raise SystemExit(f'{case}: guards changed')
            if after[16:-16] != words:
                got = struct.unpack('<18I', after[16:-16]); exp = struct.unpack('<18I', words)
                bad = [f'texel {k}: {g:08x}, a GB10 has {e:08x}' for k, (g, e) in enumerate(zip(got, exp)) if g != e]
                raise SystemExit(f'{case}: memory after differs from GB10: ' + '; '.join(bad))
            print(f'{case}: GB10 sync {err}; memory after and guards equal GB10' + (' (texel 10 = c0de0321)' if words != seed else ''))
    print('PASS')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
