"""Reads the text of the launcher, and builds and runs nothing: a launch inside another one is refused before anything else.

    python3 -IB tests/launch_inside/source.py [ROOT]

Without that a launch inside takes the lanes of the one around it, and what follows has no defined end. So a tree without it is told from its text, and
check.cpp is not run there."""
import re
import sys
from pathlib import Path

FIRST = (
    ('emu/cuda_emu.cpp', 'void launch_grid(', 'const InGrid whole_launch;'),
    ('emu/cuda_emu.cpp', '  InGrid()', 'if (in_grid) stop("a launch from inside a kernel");'),
    ('emu/launch_ex.h', 'inline void launch_config(', 'if (B.cur || launching()) stop("a launch from inside a kernel");'),
)


def first_statement(text, head):
    if text.count(head) != 1:
        return f'nothing: "{head.strip()}" is there {text.count(head)} times'
    body = text[text.index('{', text.index(head)) + 1:]
    body = re.sub(r'\s*(//[^\n]*|/\*.*?\*/)', '', body, flags=re.S)
    return ' '.join(body[:body.index(';') + 1].split())


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    wrong = 0
    for name, head, want in FIRST:
        first = first_statement((root / name).read_text(), head)
        if first != want:
            wrong += 1
            print(f'{name}, {head.strip()}: begins with\n  {first}\n and not with\n  {want}')
    print(f'{len(FIRST)} places, {wrong} without the check at the start')
    return wrong != 0


if __name__ == '__main__':
    sys.exit(main())
