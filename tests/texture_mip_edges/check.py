"""check.py REPLAY: reads a few steps around the edges of smaller mipmap levels give the digests of a GB10, and clamp for another address mode or another level does not."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIDES = [2, 3, 5, 7, 16, 33, 100, 255, 1000, 1023, 4095, 8192, 8193, 10000, 12345, 16384]
NAMES = [f'{axis}/{side}/levels{side.bit_length()}/{mode}' for side in SIDES for axis in ('line-x', 'plane-x', 'plane-y', 'volume-z') for mode in ('wrap', 'clamp', 'mirror', 'border')]
BORDER, EDGE = 26772, 16797  # reads of the border on a smaller level, and beside them of the first or last texel there


def run(program, *args):
    done = subprocess.run([program, *args], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{args} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = [line.split(' ') for line in done.stdout.splitlines()]
    if [line[0] for line in lines] != NAMES:
        sys.exit(f'{args}: other lines than those of the GB10')
    return lines


def main():
    golden = [line.split(' ') for line in (Path(__file__).parent / 'gb10.txt').read_text().splitlines()]
    if [line[0] for line in golden] != NAMES:
        sys.exit('gb10.txt is not whole')
    border = [line for line in golden if line[0].endswith('/border')]
    if (sum(int(line[1]) for line in border), sum(int(line[2]) for line in border)) != (BORDER, EDGE) or not all(int(line[1]) and int(line[2]) for line in border):
        sys.exit('gb10.txt has other reads of the border and beside it')
    with ThreadPoolExecutor(4) as pool:
        exact, clamp, less, more = pool.map(lambda args: run(sys.argv[1], *args), ([], ['clamp'], ['less'], ['more']))
    wrong = [a[0] for a, b in zip(exact, golden) if a != b]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: {" ".join(wrong[:20])}')
    for name, got, due in (('clamp for the other address modes', clamp, lambda line: not line.endswith('/clamp')), ('a level less', less, lambda line: True), ('a level more', more, lambda line: True)):
        if any((a[3] != b[3]) != due(b[0]) for a, b in zip(got, golden)):
            sys.exit(f'{name} goes unnoticed, or changes other lines')
    print(f'{len(golden)} lines of 1,024 reads like the GB10. With the address mode border {BORDER} reads of a smaller level give the border, and {EDGE} the first or last texel')
    print('clamp changes each of the 192 other lines, a level less or more all 256')


if __name__ == '__main__':
    main()
