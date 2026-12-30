"""check.py REPLAY: every line of the GB10 again, and wrong answers that must show in exactly the lines that ask for them."""
import resource, subprocess, sys
from pathlib import Path

LINES = {'array': 10, 'one level': 10, 'levels': 10, 'level': 36, 'view': 16, 'channel': 48, 'no flag': 2}
# In how many lines of each group another level, the array instead of the view, or another channel shows.
WRONG = {
    'level': {'levels': 10, 'level': 36, 'view': 16, 'channel': 28, 'no flag': 1},
    'array': {'view': 12, 'channel': 14},
    'channel': {'array': 10, 'one level': 10, 'levels': 10, 'level': 36, 'view': 16, 'channel': 36, 'no flag': 2},
}
OFFSET = 'a texture offset in tex2Dgather of several mipmap levels is not there'


def run(*command, code=0):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)))
    if done.returncode != code:
        sys.exit(f'{command} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done


def groups(lines):
    names = [line.split(' ', 1)[1].split('/')[0] for line in lines]
    return {name: names.count(name) for name in LINES if name in names}


def main():
    replay = sys.argv[1]
    taken = (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()
    if groups(taken) != LINES or [int(line.split(' ', 1)[0]) for line in taken] != list(range(sum(LINES.values()))):
        sys.exit('gb10.txt does not have the lines that were planned')
    got = run(replay).stdout.splitlines()
    if got != taken:
        wrong = [f'  {a}\n  GB10: {b}' for a, b in zip(got, taken) if a != b]
        sys.exit(f'{len(got)} lines, and {len(wrong)} are not those of the GB10:\n' + '\n'.join(wrong[:5]))
    for how, expected in WRONG.items():
        other = run(replay, how).stdout.splitlines()
        shows = groups([b for a, b in zip(other, taken) if a != b])
        if len(other) != len(taken) or shows != expected:
            sys.exit(f'the wrong {how} shows in {shows}, not in {expected}')
    if OFFSET not in run(replay, 'offset', code=-6).stderr:
        sys.exit('an offset with several levels does not stop with its name')
    print(f'{len(taken)} lines of 512 reads are those of the GB10; ' + ', '.join(f'a wrong {how} shows in {sum(expected.values())}' for how, expected in WRONG.items()) + '; an offset with several levels stops')


if __name__ == '__main__':
    main()
