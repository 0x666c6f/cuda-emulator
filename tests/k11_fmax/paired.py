# SPDX-License-Identifier: Apache-2.0
"""AArch64 regression control: only the original K11 wrapper gets the opt-in."""
import argparse
import hashlib
from pathlib import Path
import platform
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k11_fmax import check as f
from k11_extend import check as k

BASE = 'bac1434c8eec47b7cac1f8bb6c4e99e90c07b7d9'
TREE = 'b94bd6ae17e4042ce17b5b2918444cc06f88e4b7'


def base_headers(repo, root):
    def git(*args):
        p = k.run('git', '--no-replace-objects', '-C', repo, *args)
        k.need(p.returncode == 0, f'need emulator commit {BASE} locally')
        return p.stdout

    k.need(git('rev-parse', BASE + '^{tree}').decode().strip() == TREE, 'wrong emulator base tree')
    names = git('ls-tree', '-r', '--name-only', BASE, '--', 'emu', 'adapters/sparkplug/cuda_emu.h')
    for name in names.decode().splitlines():
        if name.endswith('.h'):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(git('show', f'{BASE}:{name}'))


def compare(tmp, cc, common):
    cases = f.inputs()
    data = b''.join(struct.pack('<512H', *c.qkv) for c in cases)
    # Pin all 257 wire images, including signs, payloads, and the final all-NaN warp.
    k.need(hashlib.sha256(data).hexdigest() == '38e1c25d52176a823a8bb1eef8a349750b6f3e8bad839a09a3bba8b99e38323c',
           'review changed K11 paired inputs')
    for mode in ('default', 'opt'):
        exe = tmp / mode
        f.build(cc, tmp / (mode + '.o'), *common, '-Wl,--no-undefined', '-o', exe)
        # The driver's scalar path must still use the host max, even beside the opted-in wrapper.
        pair = k.run(exe, 'pairs', data=f.PAIR.pack(0x7f810000, 0x44000000))
        k.need(pair.returncode == 0 and not pair.stderr and len(pair.stdout) == 4, 'driver scalar output')
        bits, = struct.unpack('<I', pair.stdout)
        k.need((bits & 0x7fffffff) > 0x7f800000, f'{mode}: driver lost host NaN behavior')
        p = k.run(exe, data=data)
        k.need(p.returncode == 0 and not p.stderr, f'{mode} exit {p.returncode} {p.stderr[:200]}')
        stride = 264 + 4 * (8 + k.EXTRA)
        k.need(len(p.stdout) == stride * len(cases), f'{mode} output size')
        lost = 0
        for i, c in enumerate(cases):
            sel, images = c.expected()
            want = images[0]
            k.need(want[-8:] == struct.pack('<ff', 2, 2), 'oracle scale')
            # Only a signaling partner at lane 16 can lose the 512 in this fixture.
            if mode == 'default' and 0x7f81 <= (c.kv[0][0][16] & 0x7fff) <= 0x7fbf:
                lost += 1
                codes = bytes(k.code(v, -8) for row in c.kv[0] for v in row)
                want = codes + struct.pack('<ff', 2**-8, 2**-8)
            got = p.stdout[i * stride:(i + 1) * stride]
            k.need(got == want + sel, f'{mode} {c.name}: KV or selection mismatch')
        k.need(lost == (126 if mode == 'default' else 0), 'unexpected signaling case count')
        print(f'{mode}: {len(cases)} exact images, {lost} at scale 1/256, SHA256 {hashlib.sha256(p.stdout).hexdigest()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sparkplug')
    parser.add_argument('--emulator', default=k.ROOT, help='local emulator Git repository containing #107')
    args = parser.parse_args()
    k.need(platform.machine() == 'aarch64' and sys.byteorder == 'little', 'requires little-endian AArch64')
    with tempfile.TemporaryDirectory(prefix='k11-paired-') as name:
        tmp = Path(name)
        base = tmp / 'base'
        base_headers(args.emulator, base)
        f.sources(args.sparkplug, tmp)
        cc = k.compiler(tmp, False)
        # Keep the consumer include paths, replacing only the emulator paths for the baseline.
        paths = {f'-I{k.ROOT / d}': f'-I{base / d}' for d in ('adapters/sparkplug', 'emu', 'emu/include')}
        k.need(paths.keys() <= set(cc), 'base include paths')
        old = [paths.get(arg, arg) for arg in cc]
        wrapper = tmp / f.WRAPPER
        f.build(old, '-c', wrapper, '-o', tmp / 'base.o')
        f.build(cc, '-c', wrapper, '-o', tmp / 'default.o')
        default = (tmp / 'default.o').read_bytes()
        k.need(default and default == (tmp / 'base.o').read_bytes(), 'default wrapper object differs from #107')
        print(f'#107 and default wrapper objects identical, SHA256 {hashlib.sha256(default).hexdigest()}')
        f.build(cc, f.FLAG, '-c', wrapper, '-o', tmp / 'opt.o')
        opt = (tmp / 'opt.o').read_bytes()
        k.need(default != opt, 'opt-in did not change the wrapper object')
        print(f'opt-in wrapper SHA256 {hashlib.sha256(opt).hexdigest()}')
        common = []
        for source in (k.CORE / 'api.cpp', k.CORE / 'cuda_emu.cpp', k.ADAPTER / 'runtime.cpp', f.HERE / 'probe.cpp'):
            obj = tmp / (source.stem + '.o')
            f.build(cc, '-c', source, '-o', obj)
            common.append(obj)
        compare(tmp, cc, common)


if __name__ == '__main__':
    main()
