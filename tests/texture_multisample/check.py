"""check.py REPLAY: multisample.cu on the emulator gives every line of a GB10 in gb10.txt.xz, bit for bit, and each fault of the replay changes
the lines it names."""
import hashlib, lzma, subprocess, sys
from pathlib import Path

LINES = 40041
SHA256 = '0c143fb0e704eccaec8179d4a6b0405f2516d9d5235fe1750be2d26e1fb64e1e'  # of the text in gb10.txt.xz
FAULTS = {'sample': 8364, 'order': 845, 'edge': 3093}  # lines that each fault changes


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=200)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def main():
    text = lzma.open(Path(__file__).resolve().parent / 'gb10.txt.xz', 'rt').read()
    golden = text.splitlines()
    if hashlib.sha256(text.encode()).hexdigest() != SHA256 or [line.split(' ')[0] for line in golden] != [str(n) for n in range(LINES)]:
        sys.exit('gb10.txt.xz is not whole')
    exact = run(sys.argv[1])
    wrong = [' '.join(line.split(' ')[:4]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10 ({len(exact)} lines): ' + '; '.join(wrong[:6]))
    for fault, lines in FAULTS.items():
        out = run(sys.argv[1], fault)
        changed = sum(a != b for a, b in zip(out, golden)) + abs(len(out) - len(golden))
        if changed != lines:
            sys.exit(f'the fault {fault} changes {changed} lines, not {lines}')
    zeros = sum(all(w.startswith(('00000000,00000000,00000000,00000000', '00000000,00000000,5a5a5a5a')) for w in line.split(' ')[3:]) for line in golden[:-1])
    print(f'{len(golden)} lines like the GB10, {zeros} of them all 0; faults change ' + ', '.join(f'{n} ({f})' for f, n in FAULTS.items()))


if __name__ == '__main__':
    main()
