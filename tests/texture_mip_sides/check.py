"""check.py REPLAY: volumes whose smaller mipmap levels have one slice, read with a linear filter, have the digests of a GB10 in ../texture/golden.txt, and no filter, another level or another
address mode in y do not."""
import subprocess, sys
from pathlib import Path

CASES = 49
AT_THE_END = ['1078', '2332']  # these read their last level already
WRAP = ['1136', '2918']  # normalized coordinates and wrap in y, with more rows than one on a smaller level
ENDS, INSIDE = 6988, 7306  # reads of a smaller level alone: with a texel of the first or last row or column, and with none
MODES, CHANGED = 25, 4455  # cases that another address mode in y changes, and reads. The others have one row, or no normalized coordinates, so that wrap and mirror are clamp


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != CASES or any(len(case) != 12 for case in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [' '.join(case[:2]) for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {CASES} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    for number, name, exact, _, _, point, more, less, mode, _, _, changed in cases:
        for what, digest, shows in (('no filter', point, True), ('a level more', more, number not in AT_THE_END), ('a level less', less, True), ('another address mode', mode, int(changed) > 0)):
            if (digest != exact) != shows:
                sys.exit(f'{what} goes unnoticed, or shows where there is none: case {number}, {name}')
    counts = tuple(sum(int(case[n]) for case in cases) for n in (9, 10, 11)), sum(case[11] != '0' for case in cases)
    if counts != ((ENDS, INSIDE, CHANGED), MODES) or not all(int(case[11]) for case in cases if case[0] in WRAP):
        sys.exit(f'the reads are not those that were checked: {counts}')
    print(f'{CASES} cases like the GB10, with {ENDS} reads at the ends of smaller levels and {INSIDE} inside. No filter and a level less change all, a level more {CASES - len(AT_THE_END)}, '
          f'another address mode in y {MODES}')


if __name__ == '__main__':
    main()
