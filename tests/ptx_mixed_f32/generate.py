# SPDX-License-Identifier: Apache-2.0
"""Write mixed.cu: the 56 forms of add, sub and fma with an FP16 or BF16 operand and an FP32 result that ptxas 13.5 takes for sm_121a."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def forms():
    for op in ('add', 'sub', 'fma'):
        for rnd in ([''] if op == 'fma' else ['']) + ['.rn', '.rz', '.rm', '.rp']:
            if op == 'fma' and rnd == '':
                continue
            for sat in ('', '.sat'):
                for half in ('f16', 'bf16'):
                    yield f'{op}{rnd}{sat}.f32.{half}'


FORMS = list(forms())
assert len(FORMS) == 56, len(FORMS)
# The two seeded faults of the mutant build: a form replaced by its neighbour
MUTATED = {FORMS.index('add.rz.sat.f32.bf16'): 'add.rn.sat.f32.bf16', FORMS.index('fma.rm.f32.f16'): 'fma.rp.f32.f16'}


def line(i, form, spelling):
    if form.startswith('fma'):
        return f'  asm volatile("{spelling} %0, %1, %2, %3;" : "=f"(out[{i}]) : "h"(a), "h"(b), "f"(c));'
    return f'  asm volatile("{spelling} %0, %1, %2;" : "=f"(out[{i}]) : "h"(a), "f"(c));'


def body():
    out = []
    for i, form in enumerate(FORMS):
        if i in MUTATED:
            out += ['#ifdef MUTANT', line(i, form, MUTATED[i]), '#else', line(i, form, form), '#endif']
        else:
            out.append(line(i, form, form))
    return '\n'.join(out)


TEMPLATE = (HERE / 'mixed.cu.in').read_text()

if __name__ == '__main__':
    (HERE / 'mixed.cu').write_text(TEMPLATE.replace('@FORMS@', str(len(FORMS))).replace('@BODY@', body()))
    print('\n'.join(FORMS))
