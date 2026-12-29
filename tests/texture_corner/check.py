"""check.py REPLAY REFERENCE: reads at the corners of seamless cubemaps with NaN and infinite texels. The emulator and a reference without it must both give every
word that a GB10 gave, and wrong blends must not."""
import hashlib, lzma, subprocess, sys
from pathlib import Path

# An older capture of the first 288 reads, in FP32 with each face marked, noted only whether x was NaN. This is the hash of its 1,728 answers.
RETAINED = 'f3dcdfe6fc360524d569c78d67700ae92a068052ab2438e07344ed4266c00e1d'
FIRST = 288  # the reads with one coordinate in the middle of a texel; in those after them the missing texel has a weight
NAN, INFINITE = {'7fffffff', '7fffe000'}, {'7f800000', 'ff800000'}
FAULTS = ['a texel without a weight is left out', 'the weight of the missing texel is lost', 'all of it goes to the opposite texel',
          'the rest of it goes to a neighbor', 'the first face goes on over its edge']


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command} ended with {done.returncode}: {done.stderr[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def differing(got, golden):
    """The words that are not those of the GB10, as (line, channel)."""
    if len(got) != len(golden) or any(a[:3] != b[:3] for a, b in zip(got, golden)):
        sys.exit(f'{len(got)} reads, and {len(golden)} of a GB10, or in another order')
    return {(n, c) for n, (a, b) in enumerate(zip(got, golden)) for c in range(4) if a[3 + c] != b[3 + c]}


def main():
    golden = [line.split(' ') for line in lzma.open(Path(__file__).parent / 'gb10.txt.xz', 'rt').read().splitlines()]
    old = ''.join(f'nan face {marked} read {read}: {"nan" if x in NAN else "number" if x == "3f800000" else "other"}\n'
                  for kind, marked, read, x, *_ in golden if kind == 'fp32' and int(read) < FIRST)
    if len(golden) != 6912 or hashlib.sha256(old.encode()).hexdigest() != RETAINED:
        sys.exit('the words are not those of the older capture')
    for name, program in (('the emulator', sys.argv[1]), ('the reference', sys.argv[2])):
        got = run(program)
        wrong = differing(got, golden)
        for n, c in sorted(wrong)[:20]:
            print(f'{name}: {" ".join(golden[n][:3])} {"xyzw"[c]}: {got[n][3 + c]}, on a GB10 {golden[n][3 + c]}')
        if wrong:
            sys.exit(f'{name}: {len(wrong)} of {4 * len(golden)} words differ')
    for number, fault in enumerate(FAULTS, 1):
        got = run(sys.argv[2], str(number))
        wrong = differing(got, golden)
        early = {word for word in wrong if int(golden[word[0]][2]) < FIRST}
        # What is left out is a NaN or an infinity, and only where a texel has no weight. A wrong share of the weight only shows where there is one.
        lost = all(golden[n][3 + c] in NAN | INFINITE for n, c in wrong)
        if not wrong or (number == 1 and (wrong != early or not lost)) or (number in (2, 3, 4) and early):
            sys.exit(f'{fault}: went unnoticed, or changed other reads than it is about')
        print(f'{fault}: {len(wrong)} words differ')
    words = [word for line in golden for word in line[3:]]
    nan, infinite = sum(word in NAN for word in words), sum(word in INFINITE for word in words)
    print(f'{len(words)} words like the GB10: {nan} NaN, {infinite} infinite and {len(words) - nan - infinite} finite')


if __name__ == '__main__':
    main()
