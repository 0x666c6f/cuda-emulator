"""check.py REPLAY: types of 8 and 16 bits, read without a filter from smaller mipmap levels and the border beside them, have the low bits of words whose digests are those of a GB10 in
../texture/golden.txt. Clamp for border, another level, the nearest number and the high bits do not."""
import subprocess, sys
from pathlib import Path

TYPES, CASES, MORE = 17, 277, 260  # a level more shows in as many cases; the others are at their last level
# Over all cases: the types that show clamp for border, a level more, a level less, the nearest number and the high bits; the reads of the border beside a smaller level, and of a texel in one.
FOUND = (4542, 4253, 4542, 3714, 4709, 31708, 43931)


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if len({case[0] for case in cases}) != CASES or len(cases) != CASES or any(len(case) != 11 for case in cases):
        sys.exit('other cases than those that were checked')
    for number, name, words, low, *others in cases:
        if words != golden[int(number)]:
            sys.exit(f'unlike the GB10: case {number}, {name}')
        if low != '1':
            sys.exit(f'a type of 8 or 16 bits has not the low bits of its words: case {number}, {name}')
        clamp, _, less, nearest, high, outside, inside = map(int, others)
        if not (clamp and less and nearest and high == TYPES and outside and inside):
            sys.exit(f'a wrong read goes unnoticed, or the border or a smaller level is not read: case {number}, {others}')
    found = tuple(sum(int(case[k]) for case in cases) for k in range(4, 11))
    if found != FOUND or sum(case[5] != '0' for case in cases) != MORE:
        sys.exit(f'the controls are not those that were checked: {found}')
    print(f'{CASES} cases of 384 reads into {TYPES} types: the low bits of the words of the GB10, with {FOUND[5]} reads of the border beside a smaller level and {FOUND[6]} of a texel in one')


if __name__ == '__main__':
    main()
