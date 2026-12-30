"""limit_filter.py PROGRAM: the reference of limit_filter.cpp gives each line that a GB10 gave: what the calls answer at the longest sides and one texel
over them, and what reads with a linear filter give. Each fault must change exactly the lines that it is about."""
import subprocess, sys
from pathlib import Path

LONG = ('1d', '2dx', '2dpitchx')  # plain, and over 65,536
FINE = LONG + ('1dlayered', '2dmipmapx', '2dmipmapy', '3dz')  # 23 digits; the others have 22


def results(text):
    """What each line is about, and its result: '5 read 2dx/131071/unit/wrap digest'."""
    found = {}
    for number, line in enumerate(text.splitlines()):
        n, kind, name, result = line.split(' ')
        if n != str(number) or (kind, name) in found:
            sys.exit(f'a line is missing, or there twice: {line}')
        found[kind, name] = result
    return found


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command} ended with {done.returncode}: {done.stderr[-300:]}')
    return results(done.stdout)


def unit(shapes):
    return lambda kind, shape, way: kind == 'read' and way.startswith('unit') and shape in shapes


def all_reads(kind, shape, way):
    return kind == 'read'


FAULTS = [  # what is wrong, and which lines it must change: these and no others. None: some reads, as chance has it
    ('22 digits on all sides over 8,192, the old rule', unit(FINE)),
    ('23 digits on all of them', unit(('2dy', '2dpitchy', '3dx'))),
    ('a weight is cut, not rounded', None),
    ('no filter', all_reads),
    ('the next texel', all_reads),
    ('the weights of the two texels swapped', all_reads),
]


def main():
    golden = results((Path(__file__).parent / 'limit_filter.txt').read_text())
    found = run(sys.argv[1])
    wrong = [key for key in golden.keys() | found.keys() if golden.get(key) != found.get(key)]
    for key in sorted(wrong)[:20]:
        print('unlike the GB10:', *key, found.get(key), '| it gave:', golden.get(key))
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    reads = {key for key in golden if key[0] == 'read'}
    for number, (fault, about) in enumerate(FAULTS, 1):
        other = run(sys.argv[1], str(number))
        changed = {key for key in golden if other.get(key) != golden[key]}
        if other.keys() != golden.keys() or not changed or not changed <= reads:
            sys.exit(f'{fault}: went unnoticed, or changed an answer of a call')
        if about and changed != {(kind, name) for kind, name in golden if about(kind, name.split('/')[0], '/'.join(name.split('/')[2:]))}:
            sys.exit(f'{fault}: other lines than it is about')
        print(f'{fault}: {len(changed)} lines of reads differ')
    # One texel more than a GB10 takes: the refusal of every shape, and no read.
    other = run(sys.argv[1], str(len(FAULTS) + 1))
    refused = {key for key, result in golden.items() if key[0] != 'read' and result != 'error-0'}
    if len(refused) != 10 or {key for key in golden if other.get(key) != golden[key]} != refused:
        sys.exit('a limit that is one too high went unnoticed')
    print(f'a limit that is one too high: {len(refused)} refusals differ')
    print(f'{len(golden) - len(reads)} answers, and {len(reads)} lines of 1,024 filtered reads, like the GB10')


if __name__ == '__main__':
    main()
