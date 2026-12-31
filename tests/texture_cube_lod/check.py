"""check.py REPLAY: texCubemapLod and texCubemapLayeredLod have the digests of a GB10 in ../texture/golden.txt, and the next face, the next cubemap, the first cubemap for a layer
that is not there, no seamless filter, and another level do not."""
import subprocess, sys
from pathlib import Path

CASES, FIRST, LAST = 169, 19, 2939
# How many cases can go wrong in each way, and how many of these change. The others have one cubemap only, no seamless filter, or one level only. In twelve cases the limits of
# the texture leave one level.
FAULTS = {'the next face': (169, 169), 'the next cubemap': (70, 70), 'the first cubemap for a layer that is not there': (70, 70), 'no seamless filter': (13, 13),
          'a level more': (61, 49), 'a level less': (61, 49)}
READS, OUTSIDE = 64896, 23500


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    numbers = [int(case[0]) for case in cases]
    if len(set(numbers)) != CASES or (numbers[0], numbers[-1]) != (FIRST, LAST) or any(len(case) != 12 for case in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [' '.join(case[:2]) for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    for number, name, *_, faces, _, _ in cases:
        if faces != '111111':
            sys.exit(f'a face without a read that shows the next face: case {number}, {name}: {faces}')
    counts = [(sum(case[3 + i] != '-' for case in cases), sum(case[3 + i] not in ('-', case[2]) for case in cases)) for i in range(len(FAULTS))]
    reads = sum(int(case[10]) for case in cases), sum(int(case[11]) for case in cases)
    if counts != list(FAULTS.values()) or reads != (READS, OUTSIDE):
        sys.exit(f'the cases are not those that were checked: {counts}, {reads}')
    print(f'{len(cases)} cases, {READS} reads like the GB10, {OUTSIDE} of them with a layer that is not there; each of the six faces shows in every case')
    for fault, (some, changed) in FAULTS.items():
        print(f'{fault}: {changed} of {some} cases change')


if __name__ == '__main__':
    main()
