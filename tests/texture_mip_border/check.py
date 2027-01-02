"""check.py REPLAY: reads without a filter from smaller mipmap levels, and of the border beside them, have the digests of a GB10 in ../texture/golden.txt, and the
texel at the edge or another level does not."""
import subprocess, sys
from pathlib import Path

CHANNELS = {'x1': 96, 'x2': 82, 'x4': 99}
MORE, BORDER, SMALLER = 260, 44246, 43931  # cases that a level more changes; reads of the border, and of a texel in a smaller level


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 8 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    counts = {channels: sum(case[1].split('/')[1].endswith(channels) for case in cases) for channels in CHANNELS}
    if counts != CHANNELS or len(cases) != sum(CHANNELS.values()):
        sys.exit(f'the cases are not those that were checked: {counts}')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases differ')
    for number, name, exact, edge, more, less, border, smaller in cases:
        if not int(border) or not int(smaller):
            sys.exit(f'no read of the border, or none of a smaller level: case {number}, {name}')
        if edge == exact or less == exact:
            sys.exit(f'{"the texel at the edge" if edge == exact else "a level less"} goes unnoticed: case {number}, {name}')
    # A level more shows only if there is one.
    found = sum(case[4] != case[2] for case in cases), sum(int(case[6]) for case in cases), sum(int(case[7]) for case in cases)
    if found != (MORE, BORDER, SMALLER):
        sys.exit(f'the controls are not those that were checked: {found}')
    print(f'{len(cases)} cases like the GB10, with {BORDER} reads of the border and {SMALLER} of a smaller level; '
          f'the texel at the edge and a level less change all, a level more {MORE}')


if __name__ == '__main__':
    main()
