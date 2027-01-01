"""Write video_scalar_mad.cu from template.cu: scalar vmad with every u32/s32 type triple, with and without .sat, with
no shift, .shr7 or .shr15, except the plain vmad.u32.u32.u32 (lowered with tests/ptx_video_scalar_misc): the 14 of those 47 forms whose GB10 result is the PTX ISA rule. The other 33
(refused.json) stay refused (README.md). With --all it writes all 47, as captured in GB10 jobs 3766 and 3767."""
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REFUSED = set(json.loads((HERE / 'refused.json').read_text()))


def all_forms():
    for d, a, b in itertools.product(('u32', 's32'), repeat=3):
        for sat in ('', '.sat'):
            for scale in ('', '.shr7', '.shr15'):
                name = f'vmad.{d}.{a}.{b}{sat}{scale}'
                if name != 'vmad.u32.u32.u32':
                    yield name


def forms():
    return [op for op in all_forms() if op not in REFUSED]


if __name__ == '__main__':
    fs = list(all_forms() if len(sys.argv) > 3 and sys.argv[3] == '--all' else forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
