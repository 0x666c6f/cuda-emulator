"""check.py REPLAY: texCubemap and texCubemapLayered have the digests of a GB10 in ../texture/golden.txt, and the next face, the next cubemap, the first cubemap for a layer
that is not there, and closed seams do not."""
import subprocess, sys
from pathlib import Path

CASES = [n for n in range(2944) if n % 23 in (16, 17)]
# How many cases can go wrong in each way. The others have one cubemap only, or no seamless filter.
FAULTS = {'the next face': 256, 'the next cubemap': 92, 'the first cubemap for a layer that is not there': 92, 'no seamless filter': 49}
READS, OUTSIDE = 98304, 34787


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if [case[0] for case in cases] != [str(n) for n in CASES] or any(len(case) != 10 for case in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [' '.join(case[:2]) for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    for number, name, exact, *others, faces, _, _ in cases:
        for fault, digest in zip(FAULTS, others, strict=True):
            if digest == exact:
                sys.exit(f'{fault} goes unnoticed: case {number}, {name}')
        if faces != '111111':
            sys.exit(f'a face without a read that shows the next face: case {number}, {name}: {faces}')
    counts = [sum(case[3 + i] != '-' for case in cases) for i in range(len(FAULTS))]
    reads = sum(int(case[8]) for case in cases), sum(int(case[9]) for case in cases)
    if counts != list(FAULTS.values()) or reads != (READS, OUTSIDE):
        sys.exit(f'the cases are not those that were checked: {counts}, {reads}')
    print(f'{len(cases)} cases, {READS} reads like the GB10, {OUTSIDE} of them with a layer that is not there; each of the six faces shows in every case')
    for fault, count in FAULTS.items():
        print(f'{fault}: {count} cases change')


if __name__ == '__main__':
    main()
