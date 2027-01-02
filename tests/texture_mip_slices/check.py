"""check.py REPLAY: volumes that are read with a linear filter at the first and the last slice of smaller mipmap levels have the digests of a GB10 in ../texture/golden.txt, and no filter, the next
slice or another level in their place does not."""
import subprocess, sys
from pathlib import Path

DRAWN = [55, 204, 411, 423, 1366, 1906, 2079, 2217, 2401, 2470, 2596]  # six slices, then three, then one, with each address mode in depth
FINE = list(range(3217, 3313, 4))  # eight slices, then four, two and one, clamped, with texels whose exponents are far apart
AT_THE_END = 204  # this case is at its last level already
READS = [5039, 14046, 4975, 14105]  # of smaller levels: the first slice alone, the first and others, the last alone, the last and others


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [(int(line.split(' ')[0]), line.split(' ', 1)[1].rsplit(' ', 9)) for line in done.stdout.splitlines()]
    if [number for number, _ in cases] != DRAWN + FINE:
        sys.exit('other cases than those that were checked')
    wrong = [f'case {number}, {words[0]}' for number, words in cases if words[1] != golden[number]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:10]))
    for number, (name, exact, *others) in cases:
        for what, digest in zip(('no filter', 'the next slice', 'a level more', 'a level less'), others):
            if (digest == exact) != (what == 'a level more' and number == AT_THE_END):
                sys.exit(f'{what} goes unnoticed, or shows where there is none: case {number}, {name}')
        if not int(others[5]) or not int(others[7]):
            sys.exit(f'no read between the slice at an end and another: case {number}, {name}')
    reads = [sum(int(words[n]) for _, words in cases) for n in (6, 7, 8, 9)]
    if reads != READS:
        sys.exit(f'the reads are not those that were checked: {reads}')
    print(f'{len(cases)} cases like the GB10. On smaller levels {reads[0]} reads take the first slice alone, {reads[1]} the first and others, {reads[2]} the last alone and {reads[3]} the last and others; '
          'no filter, the next slice and a level less change all cases, a level more all but one')


if __name__ == '__main__':
    main()
