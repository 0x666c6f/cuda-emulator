"""check.py REPLAY: types of 8 and 16 bits, read from the smaller mipmap levels of cubemaps with derivatives and with a level, have the low bits of words whose digests are those of a GB10 in
../texture/golden.txt. Another level, the next face, the nearest number and the high bits do not."""
import subprocess, sys
from pathlib import Path

TYPES = 17
# For derivatives and for a level: the cases; the types over all of them that show a level less, a level more, the next face, the nearest number and the high bits; the reads of smaller levels alone.
FOUND = {'Grad': (98, 1612, 1468, 1612, 1360, 1666, 26827), 'Lod': (109, 1826, 1707, 1826, 1524, 1853, 25297)}


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != len(cases) or any(len(case) != 10 for case in cases):
        sys.exit('lines that are not whole, or twice there')
    for number, name, words, low, *others in cases:
        if words != golden[int(number)]:
            sys.exit(f'unlike the GB10: case {number}, {name}')
        if low != '1':
            sys.exit(f'a type of 8 or 16 bits has not the low bits of its words: case {number}, {name}')
        less, _, face, nearest, high, _ = map(int, others)  # a level more is not there in a few cases
        if not (less and face and nearest and high == TYPES):
            sys.exit(f'a wrong read goes unnoticed: case {number}, {name}, {others}')
    for kind, expected in FOUND.items():
        mine = [case for case in cases if case[1].split('/')[0].replace('+resident', '').endswith(kind)]
        found = len(mine), *(sum(int(case[k]) for case in mine) for k in range(4, 10))
        if found != expected:
            sys.exit(f'{kind}: the cases or controls are not those that were checked: {found}')
        print(f'{kind}: {found[0]} cases of 384 reads into {TYPES} types have the low bits of the words of the GB10, with {found[-1]} reads of smaller levels alone')
    if len(cases) != sum(expected[0] for expected in FOUND.values()):
        sys.exit('other cases than those that were checked')


if __name__ == '__main__':
    main()
