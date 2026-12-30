"""long_sides.py PROGRAM: the reference of long_sides.cpp gives each line that a GB10 gave: which arrays and objects are made, and, counted apart, what
reads of them give. Wrong coordinates must change exactly the lines of reads that they are about, and no line of the other kind."""
import subprocess, sys
from pathlib import Path


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command} ended with {done.returncode}: {done.stderr[-300:]}')
    return done.stdout.splitlines()


def about(line):
    """The shape, the side and the way of a line of reads: '5 fetch 2d/x/16385/unit/wrap digest'."""
    name = line.split(' ')[2].split('/')
    shape = name[0] if name[0].startswith('1d') else '/'.join(name[:2])
    side = next(int(part) for part in name if part.isdigit())
    return shape, side, name[-2:]


FAULTS = [  # what is wrong, and whether it must change a line. None: some lines, as chance has it
    ('the next texel', lambda shape, side, way: True),
    ('no texel after 16,384', lambda shape, side, way: side > 16384),
    ('the short sides swapped', lambda shape, side, way: shape not in ('1d', '1dmipmap')),
    ('22 digits for all', None),
    ('23 digits for all', None),
]


def main():
    golden = (Path(__file__).parent / 'long_sides.txt').read_text().splitlines()
    lines = run(sys.argv[1])
    if [line.split(' ')[0] for line in lines] != [str(n) for n in range(len(golden))]:
        sys.exit(f'{len(lines)} lines, and {len(golden)} of a GB10')
    wrong = [n for n, (a, b) in enumerate(zip(lines, golden)) if a != b]
    for n in wrong[:20]:
        print('unlike the GB10:', lines[n], '| it gave:', golden[n])
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    reads = {n for n, line in enumerate(golden) if line.split(' ')[1] == 'fetch'}
    for number, (fault, must) in enumerate(FAULTS, 1):
        other = run(sys.argv[1], str(number))
        changed = {n for n, (a, b) in enumerate(zip(other, golden)) if a != b}
        if len(other) != len(golden) or not changed or not changed <= reads:
            sys.exit(f'{fault}: went unnoticed, or changed a status')
        if must and changed != {n for n in reads if must(*about(golden[n]))}:
            sys.exit(f'{fault}: other lines than it is about')
        if must is None and any(about(golden[n])[2][0] != 'unit' for n in changed):
            sys.exit(f'{fault}: changed a read in texels')
        print(f'{fault}: {len(changed)} lines of reads differ')
    print(f'{len(golden) - len(reads)} limits and statuses, and {len(reads)} lines of 1,024 reads, like the GB10')


if __name__ == '__main__':
    main()
