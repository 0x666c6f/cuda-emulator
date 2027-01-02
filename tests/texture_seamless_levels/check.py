"""check.py REPLAY: seamless cubemaps of several mipmap levels have the digests of a GB10 in ../texture/golden.txt, and the next face, closed edges or another level do not."""
import subprocess, sys
from pathlib import Path

DRAWN, FINE = 14, list(range(3219, 3315, 4))  # cases drawn at random, and those with texels whose exponents are far apart
AT_THE_END = ['962', '1146', '2253', '2388']  # these read their last level already
SMALLER, OVER = 28754, 24181  # reads that take a smaller level alone; those of them that also take texels of another face


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [(line.split(' ', 1)[0], line.split(' ', 1)[1].rsplit(' ', 13)) for line in done.stdout.splitlines()]
    numbers = [int(number) for number, _ in cases]
    if numbers[DRAWN:] != FINE or len(set(numbers[:DRAWN])) != DRAWN or max(numbers[:DRAWN]) >= 2944 or any(len(words) != 14 for _, words in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [f'{number} {words[0]}' for number, words in cases if words[1] != golden[int(number)]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    for number, (name, exact, *rest) in cases:
        faces, others = rest[:6], rest[6:10]
        if any(face.endswith('!') for face in faces) or len(set(faces)) != 6:
            sys.exit(f'the texels of the next face go unnoticed on a face, or two faces are alike: case {number}, {name}')
        for what, digest in zip(('the next face', 'no seamless filter', 'a level more', 'a level less'), others):
            if (digest == exact) != (what == 'a level more' and number in AT_THE_END):
                sys.exit(f'{what} goes unnoticed, or shows where there is none: case {number}, {name}')
    counts = tuple(sum(int(words[n]) for _, words in cases) for n in (12, 13))
    if counts != (SMALLER, OVER) or any(not int(words[13]) for _, words in cases):
        sys.exit(f'the reads are not those that were checked: {counts}')
    print(f'{len(cases)} cases like the GB10, with {SMALLER} reads of a smaller level alone, {OVER} of them over an edge. The next face changes all six faces of each case, closed edges and a level less all cases, '
          f'a level more {len(cases) - len(AT_THE_END)}')


if __name__ == '__main__':
    main()
