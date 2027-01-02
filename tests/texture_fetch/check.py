"""check.py REPLAY: tex1Dfetch has the digests of a GB10 in ../texture/golden.txt and gives 0 outside, and the next texel, the nearest one for a place outside, or another read mode does not."""
import subprocess, sys
from pathlib import Path

CASES, MODES = list(range(0, 2944, 23)), 90  # the cases, and those with integers that can be read as whole numbers and as fractions
BEFORE, AFTER = 1769, 2241  # reads before the first texel and after the last


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    cases, outside = run(sys.argv[1]), run(sys.argv[1], 'words')
    if [case[0] for case in cases] != [str(n) for n in CASES] or any(len(case) != 8 for case in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [' '.join(case[:2]) for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    for number, name, exact, *others, before, after in cases:
        for what, digest in zip(('the next texel', 'the nearest texel for a place outside', 'the other read mode'), others):
            if digest == exact:
                sys.exit(f'{what} goes unnoticed: case {number}, {name}')
    counts = sum(case[5] != '-' for case in cases), sum(int(case[6]) for case in cases), sum(int(case[7]) for case in cases)
    if counts != (MODES, BEFORE, AFTER):
        sys.exit(f'the reads are not those that were checked: {counts}')
    if len(outside) != BEFORE + AFTER or any(words != ['00000000'] * 4 for _, _, *words in outside):
        sys.exit('a place outside does not give 0 in all four words')
    print(f'{len(cases)} cases like the GB10. {BEFORE} reads before the first texel and {AFTER} after the last give 0. The next texel and the nearest one change all cases, the other read mode {MODES}')


if __name__ == '__main__':
    main()
