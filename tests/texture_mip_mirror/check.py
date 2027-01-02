"""check.py REPLAY: reads without a filter that mirror to a texel of a smaller mipmap level have the digests of a GB10 in ../texture/golden.txt, and wrap, clamp or
another level in their place does not."""
import subprocess, sys
from pathlib import Path

CHANNELS = {'x1': 35, 'x2': 34, 'x4': 28}
MORE, MIRRORED, EDGE = 93, 3335, 91  # cases that a level more changes; reads of a smaller level that wrap would not give, and those of them at the very edge


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 9 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    counts = {channels: sum(case[1].split('/')[1].endswith(channels) for case in cases) for channels in CHANNELS}
    if counts != CHANNELS or len(cases) != sum(CHANNELS.values()):
        sys.exit(f'the cases are not those that were checked: {counts}')
    wrong = [case for case in cases if case[2] != golden[int(case[0])]]
    for number, name, *_ in wrong[:20]:
        print(f'unlike the GB10: case {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases differ')
    for number, name, exact, wrap, clamp, more, less, mirrored, edge in cases:
        if not int(mirrored):
            sys.exit(f'no read mirrors on a smaller level: case {number}, {name}')
        for what, digest in (('wrap', wrap), ('clamp', clamp), ('a level less', less)):
            if digest == exact:
                sys.exit(f'{what} goes unnoticed: case {number}, {name}')
    # A level more shows only if there is one.
    found = sum(case[5] != case[2] for case in cases), sum(int(case[7]) for case in cases), sum(int(case[8]) for case in cases)
    if found != (MORE, MIRRORED, EDGE):
        sys.exit(f'the controls are not those that were checked: {found}')
    print(f'{len(cases)} cases like the GB10, with {MIRRORED} reads that mirror on a smaller level, {EDGE} of them at the very edge; '
          f'wrap, clamp and a level less change all, a level more {MORE}')


if __name__ == '__main__':
    main()
