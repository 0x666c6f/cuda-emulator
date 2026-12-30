"""check.py REPLAY: reads without a filter that give the border, of texels with one and two channels, have the digests of a GB10 in ../texture/golden.txt, and
the texel at the edge or swapped lanes of the border color do not."""
import subprocess, sys
from pathlib import Path

# By channels: cases, those that notice swapped lanes, reads that give the border, and reads in which the swap shows. The others have a color with two equal lanes.
COUNTS = {'x1': [195, 130, 29920, 19909], 'x2': [182, 125, 28959, 19613]}


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 7 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases differ')
    counts = {channels: [0] * 4 for channels in COUNTS}
    for number, name, exact, edge, swapped, border, lanes in cases:
        if not int(border) or edge == exact:
            sys.exit(f'the texel at the edge in place of the border goes unnoticed: case {number}, {name}')
        if (swapped != exact) != bool(int(lanes)):
            sys.exit(f'swapped lanes change other reads than those of the border: case {number}, {name}')
        for i, n in enumerate((1, swapped != exact, int(border), int(lanes))):
            counts[name.split('/')[1][-2:]][i] += n
    if counts != COUNTS:
        sys.exit(f'the cases are not those that were checked: {counts}')
    for channels, (n, swaps, border, lanes) in counts.items():
        print(f'{n} cases of {channels[1]} channel{"s" * (channels != "x1")} like the GB10, with {border} reads of the border: the texel at the edge changes all cases, '
              f'swapped lanes {swaps} ({lanes} reads)')


if __name__ == '__main__':
    main()
