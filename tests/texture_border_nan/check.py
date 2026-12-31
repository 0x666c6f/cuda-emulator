"""check.py REPLAY: filtered reads with a border have the digests of a GB10 in ../texture/golden.txt, those at NaN and at infinities the words in words.txt, and wrong places show there alone."""
import subprocess, sys
from pathlib import Path

CASES, READS = 48, [59, 128, 6170]  # reads at NaN, at an infinity, and inside, where the filter takes no border
CHANGED = {  # of these three, how many change with
    'clamp for border': [59, 128, 0],
    'another border color': [59, 128, 0],
    'NaN as 0': [0, 0, 0],
    'NaN as minus infinity': [49, 0, 0],
    'the place 0.5 for both': [49, 112, 0],
    'infinities as 0': [0, 112, 0],
}


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def main():
    here = Path(__file__).resolve().parent
    golden = [line.split(' ')[-1] for line in (here.parent / 'texture' / 'golden.txt').read_text().splitlines()]
    cases = [line.split(' ') for line in run(sys.argv[1])]
    if len({case[0] for case in cases}) != CASES or any(len(case) != 6 + 3 * len(CHANGED) for case in cases):
        sys.exit(f'{len(cases)} lines, or lines that are not whole')
    wrong = [f'{number} {name}' for number, name, digest, *_ in cases if digest != golden[int(number)]]
    if wrong:
        sys.exit(f'{len(wrong)} of {CASES} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    words, taken = run(sys.argv[1], 'words'), (here / 'words.txt').read_text().splitlines()
    if words != taken or len(words) != sum(READS[:2]):
        sys.exit('the words at NaN and at infinities are not those of words.txt')
    sums = [sum(int(case[i]) for case in cases) for i in range(3, len(cases[0]))]
    if sums != READS + [n for counts in CHANGED.values() for n in counts]:
        sys.exit(f'the reads, or those that change, are not those that were checked: {sums}')
    print(f'{CASES} cases like the GB10. Of the reads at NaN, at infinities and inside, {READS}, there change: ' + ', '.join(f'{n} with {name}' for name, n in CHANGED.items()))


if __name__ == '__main__':
    main()
