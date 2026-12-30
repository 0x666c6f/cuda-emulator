# SPDX-License-Identifier: Apache-2.0
"""Generate inline PTX and a separately compiled native CUDA comparison."""
from pathlib import Path
import sys

ROUND = [('rn', 'Nearest'), ('rz', 'Zero'), ('rm', 'MinInf'), ('rp', 'PosInf')]
INT = ['s32', 'u32', 's64', 'u64']
REG = {'s32': 'r', 'u32': 'r', 's64': 'l', 'u64': 'l', 'f32': 'f', 'f64': 'd'}
TYPE = {'r': 'U', 'l': 'L', 'f': 'float', 'd': 'double'}
CPP = {'s32': 'int', 'u32': 'unsigned', 's64': 'long long', 'u64': 'unsigned long long',
       'f32': 'float', 'f64': 'double'}
NAME = {'s32': 'int', 'u32': 'uint', 's64': 'll', 'u64': 'ull', 'f32': 'float', 'f64': 'double'}


def cases():
    for m, _ in ROUND:
        for i in INT:
            for src in ('f32', 'f64'):
                for flush in (['', '.ftz'] if src == 'f32' else ['']):
                    yield f'cvt.{m}i{flush}.{i}.{src}'
                    yield f'cvt.{m}i{flush}.sat.{i}.{src}'
                    yield f'cvt.{m}{flush}.{src}.{i}'
                    yield f'cvt.{m}{flush}.sat.{src}.{i}'
        for dst, src in [('f32', 'f64'), ('f64', 'f64'), ('f32', 'f32')]:
            rounding = m + ('i' if dst == src else '')
            for flush in (['', '.ftz'] if dst == 'f32' else ['']):
                for sat in ('', '.sat'):
                    yield f'cvt.{rounding}{flush}{sat}.{dst}.{src}'
    for flush in ('', '.ftz'):
        for sat in ('', '.sat'):
            yield f'cvt{flush}{sat}.f64.f32'


def generate(work):
    raw, native, offsets = [], [], {}
    offset = 0
    for op in cases():
        dst, src = op.split('.')[-2:]
        out, arg = REG[dst], REG[src]
        raw.append(f'  {{ {TYPE[out]} v; asm volatile("{op} %0,%1;" : "={out}"(v) : "{arg}"({arg})); put(p, v); }}')
        offsets[op] = offset
        offset += int(dst[1:]) // 32
    (work / 'convert.inc').write_text('\n'.join(raw) + '\n')
    words = []
    for m, mode in ROUND:
        for dst, src in [(k, 'f64') for k in INT] + [('f64', k) for k in INT + ['f32']]:
            if src == 'f32':
                op = 'cvt.f64.f32'
            else:
                rnd = m + ('i' if dst in INT else '')
                op = f'cvt.{rnd}.{dst}.{src}'
            fn = NAME[src] + '2' + NAME[dst]
            native.append(f'  put(p, {fn}(raw<{CPP[src]}>({REG[src]}), cudaRound{mode}));')
            words.extend(offsets[op] + i for i in range(int(dst[1:]) // 32))
    (work / 'native.inc').write_text('\n'.join(native) + '\n')
    (work / 'counts.h').write_text(f'constexpr unsigned width = {offset}, native_width = {len(words)};\n')
    return offsets, offset, words


if __name__ == '__main__':
    data, width, compare = generate(Path(sys.argv[1]))
    print(len(data), 'opcodes,', width, 'output words per row,', len(compare), 'native words')
