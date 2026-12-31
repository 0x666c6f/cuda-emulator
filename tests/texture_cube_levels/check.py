"""check.py REPLAY: cubemap derivatives with several channels and levels give the digests of a GB10 in ../texture/golden.txt, and wrong levels, swapped channels and
the next face do not."""
import subprocess, sys
from pathlib import Path

CASES, READS, SMALLER = 90, 384, 25652  # and how many reads take channels that differ from smaller levels only
POINT, EDGE, POINT_EDGE = 62, 5394, 3657  # cases without a filter, and reads at an edge or a corner of the cube: in all cases, and in these


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len(cases) != CASES or len({case[0] for case in cases}) != CASES or any(len(case) != 9 for case in cases):
        sys.exit(f'{len(cases)} cases, not {CASES}')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {CASES} cases differ')
    more = less = 0
    for number, name, exact, up, down, swapped, face, smaller, edge in cases:
        if exact in (swapped, face):
            sys.exit(f'{"swapped channels go" if swapped == exact else "the next face goes"} unnoticed: case {number}, {name}')
        if int(smaller) and not int(edge):
            sys.exit(f'no read of a smaller level at an edge: case {number}, {name}')
        # A level more shows if there is one. A level less shows in each case that reads a smaller level.
        if down == exact and int(smaller) or down == up == exact:
            sys.exit(f'a wrong level goes unnoticed: case {number}, {name}')
        more, less = more + (up != exact), less + (down != exact)
    if (more, less, sum(int(case[7]) for case in cases)) != (83, 89, SMALLER):
        sys.exit(f'the controls are not those that were checked: {more} cases with a level more, {less} with a level less, {sum(int(case[7]) for case in cases)} reads from smaller levels')
    point = [case for case in cases if '/point/' in case[1]]
    if (len(point), *(sum(int(case[8]) for case in some) for some in (cases, point))) != (POINT, EDGE, POINT_EDGE):
        sys.exit('other reads at the edges than those that were checked')
    print(f'{CASES} cases of {READS} reads like the GB10, {SMALLER} reads with channels that differ from smaller levels only; '
          f'a level more changes {more} cases, a level less {less}, swapped channels and the next face all {CASES}; '
          f'{EDGE} reads of smaller levels are at an edge or a corner, {POINT_EDGE} of them without a filter')


if __name__ == '__main__':
    main()
