"""check.py REPLAY: volumes that are read without a filter and clamp in depth on smaller mipmap levels have the digests of a GB10 in ../texture/golden.txt, and the border, the next slice or
another level in their place does not."""
import subprocess, sys
from pathlib import Path

READS = {'549': (8, 8, 34), '929': (45, 36, 150), '2010': (27, 38, 119), '2194': (8, 14, 31), '2205': (11, 12, 48), '2539': (28, 23, 75), '2884': (6, 3, 9)}  # before, after and between the ends
WRONG = 'the border', 'the next slice', 'a level more', 'a level less'


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if [case[0] for case in cases] != list(READS) or any(len(case) != 10 for case in cases):
        sys.exit('other cases than those that were checked')
    for number, name, exact, *others in cases:
        if exact != golden[int(number)]:
            sys.exit(f'unlike the GB10: case {number}, {name}')
        for what, digest in zip(WRONG, others):
            if digest == exact:
                sys.exit(f'{what} goes unnoticed: case {number}, {name}')
        if tuple(map(int, others[4:])) != READS[number]:
            sys.exit(f'the reads are not those that were checked: case {number}, {others[4:]}')
    before, after, between = map(sum, zip(*READS.values()))
    print(f'{len(cases)} cases like the GB10. On smaller levels {before} reads before the first slice and {after} after the last give the slice at the edge, and {between} one between; '
          + ', '.join(WRONG) + ': each changes all cases')


if __name__ == '__main__':
    main()
