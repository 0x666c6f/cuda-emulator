"""check.py REPLAY: each line of fetch_types.cu is that of a GB10 in gb10.txt: tex1Dfetch into all 29 types on 36 formats of linear memory, at 64 texels and 6 places outside.
On the GB10 each type has the low bits of the four words of a uint4 read at the same place; the nearest number, the high bits and the next word do not give it.
A tex1Dfetch that reads the nearest texel for a place outside, in place of zeros, changes every line."""
import subprocess, sys
from pathlib import Path

LINES, FIELDS = 36, 8  # number, format, types, then made from the words: low bits, nearest number, high bits, next word, and last the words


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def main():
    golden = [line.split(' ') for line in (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()]
    if [line[0] for line in golden] != [str(n) for n in range(LINES)] or any(len(line) != FIELDS for line in golden):
        sys.exit('gb10.txt is not whole')
    if any(line[3] != line[2] or line[2] in line[4:7] for line in golden):
        sys.exit('on the GB10 a type does not have the low bits of its word, or another way gives it too')
    exact, clamp = run(sys.argv[1]), run(sys.argv[1], 'clamp')
    wrong = [' '.join(line[:2]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != LINES:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    if len(clamp) != LINES or any(line[2] == taken[2] or line[7] == taken[7] for line, taken in zip(clamp, golden)):
        sys.exit('reading the nearest texel for a place outside does not change every line')
    print(f'{LINES} formats of tex1Dfetch into 29 types like the GB10, each the low bits of its word; the nearest texel outside changes all {LINES}')


if __name__ == '__main__':
    main()
