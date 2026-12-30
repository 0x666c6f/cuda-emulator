# SPDX-License-Identifier: Apache-2.0
"""Expand a CUDA 13.5 instruction matrix for the GB10 and CTest compilers."""
from pathlib import Path
import argparse
import re

# CUDA C++ type, ld/st cache operator suffix, read-only load suffix.
# Taken from the output of the separate --inventory probe, not the translator.
ROWS = [
    ('half2', 'b32', 'b32'), ('half', 'b16', 'b16'),
    ('__nv_bfloat162', 'b32', 'b32'), ('__nv_bfloat16', 'b16', 'b16'),
    ('long', 's64', 'b64'), ('unsigned long', 'u64', 'b64'),
    ('char', 's8', 'b8'), ('signed char', 's8', 'b8'),
    ('short', 's16', 'b16'), ('int', 's32', 'b32'), ('long long', 's64', 'b64'),
    ('char2', 'v2.s8', 'v2.b8'), ('char4', 'v4.s8', 'b32'),
    ('short2', 'v2.s16', 'b32'), ('short4', 'v4.s16', 'v2.b32'),
    ('int2', 'v2.s32', 'b64'), ('int4', 'v4.s32', 'v4.b32'), ('longlong2', 'v2.s64', 'v2.b64'),
    ('unsigned char', 'u8', 'b8'), ('unsigned short', 'u16', 'b16'),
    ('unsigned int', 'u32', 'b32'), ('unsigned long long', 'u64', 'b64'),
    ('uchar2', 'v2.u8', 'v2.b8'), ('uchar4', 'v4.u8', 'b32'),
    ('ushort2', 'v2.u16', 'b32'), ('ushort4', 'v4.u16', 'v2.b32'),
    ('uint2', 'v2.u32', 'b64'), ('uint4', 'v4.u32', 'v4.b32'), ('ulonglong2', 'v2.u64', 'v2.b64'),
    ('float', 'f32', 'b32'), ('double', 'f64', 'b64'), ('float2', 'v2.f32', 'b64'),
    ('float4', 'v4.f32', 'v2.b64'), ('double2', 'v2.f64', 'v2.b64'),
]
POLICIES = ('ldca', 'ldcg', 'ldcs', 'ldlu', 'ldcv', 'ldg', 'stwb', 'stcg', 'stcs', 'stwt')


def cases():
    for name in POLICIES:
        policy = 'nc' if name == 'ldg' else name[2:]
        for ty, suffix, nc in ROWS:
            yield name, ty, f'{name[:2]}.global.{policy}.{nc if name == "ldg" else suffix}'


def layout(op):
    count = int(op.split('.v')[1][0]) if '.v' in op else 1
    field = op.split('.')[-1]
    width = int(field[1:])
    # nvcc uses bit registers. Byte loads widen to 16 bits for nc
    # and to 32 bits for the five caching policies.
    default = (16 if field == 'b8' else 32) if width == 8 else width
    return count, field, width, default


def variants():
    distinct = {}
    kinds = {16: 'h', 32: 'r', 64: 'l'}
    for name, ty, op in cases():
        distinct.setdefault(op, (name, ty))
        yield name, ty, op, kinds[layout(op)[3]]
    # Also exercise a conventional float/double constraint and each
    # wider integer register accepted by the inline pass, once per op.
    for op, (name, ty) in distinct.items():
        _, field, width, default = layout(op)
        if field.startswith('f'):
            yield name, ty, op, 'f' if width == 32 else 'd'
        else:
            for n, reg in kinds.items():
                if n >= width and n != default:
                    yield name, ty, op, reg


def generate(folder):
    inventory = ['#include <cuda_runtime.h>', '#include <cuda_fp16.h>', '#include <cuda_bf16.h>']
    native = []
    raw = []
    for case, (name, ty, op, reg) in enumerate(variants()):
        load = name.startswith('ld')
        call = f'*dst = __{name}(src);' if load else f'__{name}(dst, *src);'
        if case < len(ROWS) * len(POLICIES):
            inventory.append(f'extern "C" __global__ void c{case}({ty}* dst, const {ty}* src) {{ {call} }}')
        native += [f'case {case}: {{',
                   f'  const auto* src = reinterpret_cast<const {ty}*>(from);',
                   f'  auto* dst = reinterpret_cast<{ty}*>(to);',
                   f'  {call}', '  break;', '}']
        n, tail, width, _ = layout(op)
        dtype = dict(h='uint16_t', r='uint32_t', l='uint64_t', f='float', d='double')[reg]
        vector = ','.join('%' + str(j) for j in range(n))
        if n > 1:
            vector = '{' + vector + '}'
        registers = ', '.join(f'"{"=" if load else ""}{reg}"(v[{j}])' for j in range(n))
        raw += [f'case {case}: {{', f'  {dtype} v[{n}];']
        if load:
            raw += [f'  asm volatile("{op} {vector},[%{n}];" : {registers} : "l"(from) : "memory");',
                    f'  loaded<{width // 8}>(to, v);']
        else:
            raw += [f'  source<{width // 8}>(from, v);',
                    f'  asm volatile("{op} [%{n}],{vector};" :: {registers}, "l"(to) : "memory");']
        raw += ['  break;', '}']
    (folder / 'count.inc').write_text(f'constexpr unsigned operations = {sum(1 for _ in variants())};\n')
    for name, lines in [('inventory.cu', inventory), ('native.inc', native), ('raw.inc', raw)]:
        (folder / name).write_text('\n'.join(lines) + '\n')


def inventory(ptx):
    text = ptx.read_text()
    seen = set()
    for i, (name, ty, op) in enumerate(cases()):
        block = text.split(f'.entry c{i}(', 1)[1].split('\n}', 1)[0]
        ops = re.findall(r'(?m)^\s*(?:\{\s*)?(' + name[:2] + r'\.global[.a-z_0-9]+)\s+[^;]+;', block)
        if ops != [op]:
            raise SystemExit(f'__{name}({ty}) expected {op}, observed {ops}')
        seen.add(op)
    print(f'{len(ROWS) * len(POLICIES)} CUDA overloads, {len(seen)} PTX forms')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('directory', type=Path)
    args.add_argument('--inventory', type=Path)
    opt = args.parse_args()
    generate(opt.directory)
    if opt.inventory:
        inventory(opt.inventory)
