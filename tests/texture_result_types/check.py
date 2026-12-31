"""check.py REPLAY: reads of one texel into each of the 29 types that tex2D can give have the digests of a GB10 in ../texture/golden.txt. A type of 8 or 16 bits has the low bits of
its word: the nearest number, the high bits and the next word do not."""
import subprocess, sys
from pathlib import Path

CASES, READS = list(range(3184, 3208)), 64
NARROW, WIDE = 17, 12  # types with elements of 8 or 16 bits, which come first, and of 32
# In how many cases each type must show the fault: char, signed char, char1 to 4, unsigned char, uchar1 to 4, the same for short, and then all of 32 bits.
FAULTS = {'the nearest number': [22] * 9 + [18] * 4 + [20] * 4 + [0] * WIDE, 'the high bits': [24] * NARROW + [0] * WIDE, 'the next word': [22] * 9 + [24] * 20}


def main():
    golden = [line.split(' ')[-1] for line in (Path(__file__).resolve().parents[1] / 'texture' / 'golden.txt').read_text().splitlines()]
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    cases = [line.split(' ') for line in done.stdout.splitlines()]
    if [case[0] for case in cases] != [str(n) for n in CASES] or any(len(case) != 12 or case[-1] != str(READS) for case in cases):
        sys.exit('lines that are not whole, or other cases than those that were checked')
    wrong = [' '.join(case[:2]) for case in cases if case[2] != golden[int(case[0])]]
    if wrong:
        sys.exit(f'{len(wrong)} of {len(cases)} cases are unlike the GB10: ' + '; '.join(wrong[:8]))
    if any(case[3] != case[2] or '1' in case[4] for case in cases):
        sys.exit('a type does not have the low bits of the four words of its texel')
    print(f'{len(cases)} cases of {READS} reads into {NARROW + WIDE} types like the GB10, all with the low bits of their words')
    for i, (fault, counts) in enumerate(FAULTS.items()):
        shown = [sum(case[6 + 2 * i][t] == '1' for case in cases) for t in range(NARROW + WIDE)]
        if shown != counts or any(case[5 + 2 * i] == case[2] for case in cases):
            sys.exit(f'{fault}: not the types that were checked change: {shown}')
        print(f'{fault}: all cases change, in {sum(n > 0 for n in counts)} types')


if __name__ == '__main__':
    main()
