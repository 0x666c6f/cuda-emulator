"""Write video_simd_mixed.cu from template.cu: vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2 and their four-lane forms,
with and without .sat (default lane selectors and mask), for the six type triples whose types are not all the same: all 144 forms, as captured in GB10 jobs 3630 and 3631."""
import itertools
import sys

OPS = ('vadd', 'vsub', 'vavrg', 'vabsdiff', 'vmin', 'vmax')


def all_forms():
    for op in OPS:
        for n in ('2', '4'):
            for d, a, b in itertools.product(('u32', 's32'), repeat=3):
                if d == a == b:
                    continue
                for sat in ('', '.sat'):
                    yield f'{op}{n}.{d}.{a}.{b}{sat}'


def forms():
    return list(all_forms())


if __name__ == '__main__':
    fs = forms()
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
