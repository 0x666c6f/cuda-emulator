#!/usr/bin/env python3
"""A test that was there before has to be there now, or be in tests/removed.txt with a reason.

    python3 -B tools/removed_tests.py [BEFORE]

BEFORE is the first parent of HEAD: for a pull request in CI that is main, and for a commit of main the one before. It compares the
folders of tests/ and the names in add_test, in CMakeLists.txt and in each tests.cmake, as they are written there. It reads git alone and runs nothing."""
import re
import subprocess
import sys
from pathlib import Path

LISTED = 'tests/removed.txt'


class Wrong(Exception):
    pass


def git(root, *args):
    r = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
    if r.returncode: raise Wrong(f'git {args[0]}: {r.stderr.strip()}')
    return r.stdout


def tests(root, commit):
    """The folders of tests/ and the names in add_test of a commit."""
    paths = [p for p in git(root, 'ls-tree', '-rz', '--name-only', commit).split('\0') if p]
    folders = {'/'.join(p.split('/')[:2]) for p in paths if p.startswith('tests/') and p.count('/') > 1}
    names = set()
    for p in paths:
        if p == 'CMakeLists.txt' or re.fullmatch(r'tests/[^/]+/tests\.cmake', p):
            text = re.sub(r'(?m)^\s*#.*$', '', git(root, 'show', f'{commit}:{p}'))
            names |= set(re.findall(r'\badd_test\(\s*NAME\s+([^\s)]+)', text))
    return folders, names


def removed(root, before='HEAD^1', after='HEAD'):
    """What is wrong, as lines."""
    (f0, n0), (f1, n1) = tests(root, before), tests(root, after)
    try: listed = dict(re.fullmatch(r'(\S+): (\S.*)', l).groups() for l in git(root, 'show', f'{after}:{LISTED}').splitlines() if l and l[0] != '#')
    except AttributeError: return [f"{LISTED}: a line that is not 'name: reason'"]
    gone = sorted(f0 - f1) + sorted(n0 - n1)
    return [f'{x} is gone: put it into {LISTED} with a reason' for x in gone if x not in listed] + [f'{LISTED} has {x}, which is there' for x in sorted(listed) if x in f1 | n1]


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    try: wrong = removed(root, *sys.argv[1:2])
    except Wrong as e: wrong = [str(e)]
    print('\n'.join(wrong) or 'no test is gone')
    sys.exit(bool(wrong))
