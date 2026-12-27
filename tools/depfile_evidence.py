"""Offline checker for the transitive project-header subset of proof provenance.

    python3 tools/depfile_evidence.py DEPFILE.d --inputs INPUTS.json --root DIR [--workdir DIR] [--tu PATH] [--target FILE] [--json]
    python3 tools/depfile_evidence.py DEPFILE.d --inputs INPUTS.json --named-root NAME=DIR ... [--workdir DIR] [--tu PATH] [--target FILE] [--json]

Binds one translation unit and one compiler-emitted Make dependency file (-MMD)
to an independent frozen list of canonical project input paths and SHA-256
digests. Runs no compiler, signs nothing, and does not inspect system headers,
sysroot files, object files, archives, linker maps, or symbol resolution."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

SCHEMA = 'sparkplug-cuda-emulator-depfile-inputs/1'
EVIDENCE_SCHEMA = 'sparkplug-cuda-emulator-depfile-evidence/1'
SHA256_RE = re.compile(r'[0-9a-f]{64}')
NAME_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


class Wrong(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Wrong(what)


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def canon_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')


def obj(value, keys, what):
    expected = keys.split()
    need(isinstance(value, dict), f'{what} is not an object')
    need(set(value) == set(expected), f'{what} has fields {sorted(value)}, expected {sorted(expected)}')
    return value


def load_json(raw, what):
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise Wrong(f'{what} is not valid UTF-8') from None
    need('\x00' not in text, f'{what} contains NUL')

    def once(pairs):
        keys = [k for k, _ in pairs]
        need(len(set(keys)) == len(keys), f'{what} has a duplicate field')
        return dict(pairs)

    def constant(token):
        raise Wrong(f'{what} has unsupported JSON constant {token}')

    try:
        return json.loads(text, object_pairs_hook=once, parse_constant=constant)
    except ValueError:
        raise Wrong(f'{what} is not valid JSON') from None


def canonical_relpath(value, what):
    need(isinstance(value, str) and value != '', f'{what}: empty path')
    need('\\' not in value, f'{what}: backslash in path {value!r}')
    need(not any(ord(c) < 32 or ord(c) == 127 for c in value), f'{what}: control character in path {value!r}')
    need(not value.startswith(('~', '/')) and not value.endswith('/'), f'{what}: non-canonical path {value!r}')
    for part in value.split('/'):
        need(part not in ('', '.', '..'), f'{what}: non-canonical path segment in {value!r}')
    return value


def load_inputs(raw):
    data = obj(load_json(raw, 'inputs'), 'schema tu headers', 'inputs')
    need(data['schema'] == SCHEMA, f'inputs: unsupported schema {data["schema"]!r}')

    def entry(item, what):
        item = obj(item, 'path sha256', what)
        path = canonical_relpath(item['path'], what)
        digest = item['sha256']
        need(isinstance(digest, str) and SHA256_RE.fullmatch(digest), f'{what}: invalid sha256 {digest!r}')
        return {'path': path, 'sha256': digest}

    tu = entry(data['tu'], 'tu')
    need(isinstance(data['headers'], list), 'inputs: headers is not a list')
    headers = []
    seen = set()
    for index, item in enumerate(data['headers']):
        header = entry(item, f'header {index}')
        need(header['path'] != tu['path'], f'header {index}: repeats TU path {tu["path"]!r}')
        need(header['path'] not in seen, f'header {index}: duplicate header path {header["path"]!r}')
        seen.add(header['path'])
        headers.append(header)
    return {'schema': SCHEMA, 'tu': tu, 'headers': headers}


def parse_depfile(raw, repeats=False):
    """Parse a single-rule GNU -MMD/-MD Make dependency file. g++ can name a header twice: `repeats` lets a caller that wants the set accept it."""
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise Wrong('depfile is not valid UTF-8') from None
    need(text != '', 'empty depfile')
    need('\x00' not in text, 'depfile contains NUL')
    need('\r' not in text, 'depfile contains CR')

    physical = text.split('\n')
    if physical and physical[-1] == '':
        physical.pop()
    need(bool(physical), 'empty depfile')

    logical_lines = []
    buf = []
    continuing = False
    for line in physical:
        if not continuing and line.startswith('\t'):
            raise Wrong('recipe line is not supported in depfile')
        trailing_bs = len(line) - len(line.rstrip('\\'))
        need(trailing_bs < 2, 'ambiguous trailing backslashes before newline in depfile')
        if trailing_bs == 1:
            buf.append(line[:-1])
            continuing = True
        else:
            buf.append(line)
            joined = ' '.join(buf)
            buf = []
            continuing = False
            if joined.strip(' \t'):
                logical_lines.append(joined)
    need(not continuing, 'dangling line continuation at end of depfile')
    need(bool(logical_lines), 'empty depfile')
    need(len(logical_lines) == 1, f'depfile must contain one rule, got {len(logical_lines)}')

    rule = logical_lines[0]
    targets, prereqs, cur = [], [], []
    seen_colon = False
    i, n = 0, len(rule)

    def flush():
        if cur:
            (prereqs if seen_colon else targets).append(''.join(cur))
            cur.clear()

    while i < n:
        ch = rule[i]
        if ch in (' ', '\t'):
            flush()
            i += 1
        elif ch == ':':
            flush()
            need(not seen_colon, 'multiple ":" separators or unescaped colon in depfile')
            seen_colon = True
            i += 1
        elif ch == '$':
            need(i + 1 < n and rule[i + 1] == '$', 'ambiguous Make variable reference in depfile')
            cur.append('$')
            i += 2
        elif ch == '\\':
            need(i + 1 < n, 'dangling backslash in depfile')
            nxt = rule[i + 1]
            need(nxt in (' ', '#'), f'unsupported or ambiguous backslash escape \\{nxt} in depfile')
            cur.append(nxt)
            i += 2
        elif ch == '#':
            raise Wrong('comments are not supported in depfile')
        elif ch in (';', '|', '='):
            raise Wrong(f'unsupported Make operator {ch!r} in depfile')
        elif ch in ('*', '?', '[', ']'):
            raise Wrong(f'ambiguous Make wildcard {ch!r} in depfile')
        elif ch in ('"', "'"):
            raise Wrong(f'ambiguous quote {ch!r} in depfile')
        elif ord(ch) < 32 or ord(ch) == 127:
            raise Wrong('control character in depfile')
        else:
            cur.append(ch)
            i += 1
    flush()

    need(seen_colon, 'missing ":" separator in depfile')
    need(len(targets) == 1, f'depfile must name one target, got {len(targets)}')
    need(bool(prereqs), 'depfile rule has no prerequisites')
    need(repeats or len(set(prereqs)) == len(prereqs), 'duplicate prerequisite token in depfile')
    need('%' not in targets[0], 'Make pattern target is unsupported')
    need(not any(word.startswith('~') for word in targets + prereqs), 'Make tilde expansion is unsupported')
    return targets[0], prereqs


def walk_clean(raw, what, *, base=None, kind='file'):
    s = os.fspath(raw)
    need(isinstance(s, str) and s != '' and '\x00' not in s, f'{what}: invalid path')
    need('\\' not in s, f'{what}: backslash in path {s!r}')
    if kind != 'dir':
        need(not s.endswith(('/', '/.')), f'{what}: directory suffix on file path {s!r}')
    path = Path(s)
    if path.is_absolute():
        cur = Path('/')
        raw_parts = path.parts[1:]
    else:
        need(base is not None, f'{what}: relative path requires --workdir: {s}')
        cur = base
        raw_parts = path.parts

    parts = [part for part in raw_parts if part not in ('', '.')]
    missing_ancestor = False
    for index, part in enumerate(parts):
        if part == '..':
            need(not missing_ancestor and cur.exists() and not cur.is_symlink() and cur.is_dir(),
                 f'{what}: parent traversal requires existing real directory at {cur}')
            cur = cur.parent
            continue
        nxt = cur / part
        if not missing_ancestor:
            if nxt.is_symlink():
                raise Wrong(f'{what}: symlink refused: {nxt}')
            is_last = index == len(parts) - 1
            if not is_last:
                if nxt.exists():
                    need(nxt.is_dir(), f'{what}: not a directory: {nxt}')
                elif kind == 'target':
                    missing_ancestor = True
                else:
                    raise Wrong(f'{what}: missing directory {nxt}')
        cur = nxt

    if kind == 'file':
        need(not missing_ancestor and cur.is_file() and not cur.is_symlink(), f'{what}: missing regular file {cur}')
    elif kind == 'dir':
        need(not missing_ancestor and cur.is_dir() and not cur.is_symlink(), f'{what}: missing directory {cur}')
    elif kind == 'target':
        if not missing_ancestor and cur.exists():
            need(not cur.is_symlink(), f'{what}: symlink refused: {cur}')
            need(not cur.is_dir(), f'{what}: target is a directory: {cur}')
    else:
        raise ValueError(kind)
    return cur


def resolve_cli_path(raw, what, *, kind):
    s = os.fspath(raw)
    need(isinstance(s, str) and s != '' and '\x00' not in s, f'{what}: invalid path')
    base = None if Path(s).is_absolute() else walk_clean(Path(os.getcwd()), 'current working directory', kind='dir')
    return walk_clean(Path(s), what, base=base, kind=kind)


def build_roots(root, named_roots):
    need((root is not None) ^ bool(named_roots), 'supply either --root DIR or one or more --named-root NAME=DIR')
    if root is not None:
        return {'': resolve_cli_path(root, 'root', kind='dir')}

    roots = {}
    folded = set()
    items = named_roots.items() if isinstance(named_roots, dict) else named_roots
    for name, raw_dir in items:
        need(isinstance(name, str) and NAME_RE.fullmatch(name), f'invalid root name {name!r}')
        key = name.casefold()
        need(key not in folded, f'duplicate root name {name!r}')
        folded.add(key)
        roots[name] = resolve_cli_path(raw_dir, f'named root {name}', kind='dir')

    entries = list(roots.items())
    for idx, (left_name, left_dir) in enumerate(entries):
        for right_name, right_dir in entries[idx + 1:]:
            overlap = left_dir == right_dir or left_dir.is_relative_to(right_dir) or right_dir.is_relative_to(left_dir)
            need(not overlap, f'overlapping project roots {left_name!r} and {right_name!r}')
    return roots


def verify(depfile, inputs, *, root=None, named_roots=None, workdir=None, expected_tu=None, expected_target=None):
    roots = build_roots(root, named_roots)
    depfile_clean = resolve_cli_path(depfile, 'depfile', kind='file')
    inputs_clean = resolve_cli_path(inputs, 'inputs', kind='file')
    dep_stat = depfile_clean.stat()
    inp_stat = inputs_clean.stat()
    need((dep_stat.st_dev, dep_stat.st_ino) != (inp_stat.st_dev, inp_stat.st_ino), 'depfile and inputs are the same file')
    workdir_clean = resolve_cli_path(workdir, 'workdir', kind='dir') if workdir is not None else None

    dep_bytes = depfile_clean.read_bytes()
    inp_bytes = inputs_clean.read_bytes()
    spec = load_inputs(inp_bytes)

    if expected_tu is not None:
        want_tu = canonical_relpath(expected_tu, '--tu')
        need(spec['tu']['path'] == want_tu, f'--tu {want_tu!r} does not match inputs TU {spec["tu"]["path"]!r}')

    def resolve_frozen(rel_path, what):
        if '' in roots:
            return walk_clean(Path(rel_path), what, base=roots[''], kind='file')
        head, sep, tail = rel_path.partition('/')
        need(sep == '/' and tail != '' and head in roots,
             f'{what}: path {rel_path!r} does not start with a declared named root {sorted(roots)}')
        return walk_clean(Path(tail), what, base=roots[head], kind='file')

    def to_project_rel(abs_path, what):
        if '' in roots:
            base = roots['']
            need(abs_path != base and abs_path.is_relative_to(base),
                 f'{what}: path {abs_path} is outside project root {base}')
            return abs_path.relative_to(base).as_posix()
        matches = [name for name, base in roots.items() if abs_path != base and abs_path.is_relative_to(base)]
        need(len(matches) == 1, f'{what}: path {abs_path} is outside declared project roots')
        name = matches[0]
        return f'{name}/{abs_path.relative_to(roots[name]).as_posix()}'

    meta_inodes = {(dep_stat.st_dev, dep_stat.st_ino), (inp_stat.st_dev, inp_stat.st_ino)}
    used_inodes = meta_inodes.copy()

    def check_disk_entry(entry, what):
        abs_path = resolve_frozen(entry['path'], what)
        st = abs_path.stat()
        need((st.st_dev, st.st_ino) not in meta_inodes, f'{what} aliases depfile or inputs manifest')
        actual = sha256_hex(abs_path.read_bytes())
        need(actual == entry['sha256'],
             f'digest mismatch for {what} {entry["path"]}: expected {entry["sha256"]}, got {actual}')
        used_inodes.add((st.st_dev, st.st_ino))

    target_token, prereq_tokens = parse_depfile(dep_bytes)
    check_disk_entry(spec['tu'], 'TU')
    for header in spec['headers']:
        check_disk_entry(header, 'header')

    resolved_prereqs = [
        walk_clean(token, f'depfile prerequisite {idx}', base=workdir_clean, kind='file')
        for idx, token in enumerate(prereq_tokens)
    ]
    rel_prereqs = [
        to_project_rel(path, f'depfile prerequisite {idx}')
        for idx, path in enumerate(resolved_prereqs)
    ]

    tu_path = spec['tu']['path']
    need(rel_prereqs[0] == tu_path, f'first prerequisite must be TU {tu_path!r}, got {rel_prereqs[0]!r}')
    need(tu_path not in rel_prereqs[1:], f'TU {tu_path!r} appears again as a header prerequisite')

    expected_headers = {h['path'] for h in spec['headers']}
    observed_headers = set(rel_prereqs[1:])
    missing = sorted(expected_headers - observed_headers)
    extra = sorted(observed_headers - expected_headers)
    need(not missing, f'missing expected header(s) from depfile: {", ".join(missing)}')
    need(not extra, f'extra header(s) in depfile: {", ".join(extra)}')

    target_abs = walk_clean(target_token, 'depfile target', base=workdir_clean, kind='target')
    if target_abs.exists():
        target_stat = target_abs.stat()
        need((target_stat.st_dev, target_stat.st_ino) not in used_inodes,
             f'depfile target collides with input or metadata file: {target_abs}')

    if expected_target is not None:
        want_target = resolve_cli_path(expected_target, '--target', kind='target')
        need(target_abs == want_target, f'depfile target {target_abs} does not match --target {want_target}')

    sorted_headers = sorted(spec['headers'], key=lambda item: item['path'])
    evidence = {
        'schema': EVIDENCE_SCHEMA,
        'target': target_token,
        'tu': spec['tu'],
        'headers': sorted_headers,
        'depfile_sha256': sha256_hex(dep_bytes),
        'inputs_sha256': sha256_hex(inp_bytes),
        'scope': 'project_non_system_headers_only',
        'unchecked': [
            'system_headers_and_sysroot',
            'codegen_objects_archives_maps_and_symbol_resolution',
            'runtime_and_device_execution',
        ],
    }
    evidence['evidence_sha256'] = sha256_hex(canon_json(evidence))
    return evidence


def parse_named_root(spec):
    need(isinstance(spec, str) and '=' in spec, f'expected NAME=DIR for --named-root, got {spec!r}')
    name, raw_dir = spec.split('=', 1)
    need(name != '' and raw_dir != '', f'expected non-empty NAME=DIR for --named-root, got {spec!r}')
    return name, Path(raw_dir)


def main(argv=None):
    class Once(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if getattr(namespace, self.dest) is not None:
                parser.error(f'repeated option {option_string}')
            setattr(namespace, self.dest, values)

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('depfile', type=Path, help='compiler-emitted Make dependency file (.d)')
    parser.add_argument('--inputs', action=Once, type=Path, required=True, help='frozen independent project input list (JSON)')
    parser.add_argument('--root', action=Once, type=Path, help='single project root directory')
    parser.add_argument('--named-root', action='append', default=[], metavar='NAME=DIR',
                        help='named disjoint project root (repeatable, mutually exclusive with --root)')
    parser.add_argument('--workdir', action=Once, type=Path, help='compiler working directory for relative depfile paths')
    parser.add_argument('--tu', action=Once, help='expected canonical TU relative path')
    parser.add_argument('--target', action=Once, type=Path, help='expected depfile target path')
    parser.add_argument('--json', action='store_true', help='emit canonical JSON evidence summary')
    args = parser.parse_args(argv)
    try:
        named = [parse_named_root(item) for item in args.named_root] if args.named_root else None
        result = verify(
            args.depfile,
            args.inputs,
            root=args.root,
            named_roots=named,
            workdir=args.workdir,
            expected_tu=args.tu,
            expected_target=args.target,
        )
    except (Wrong, OSError, UnicodeError, RecursionError, OverflowError) as exc:
        print(f'refused: {exc}')
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        n = len(result['headers'])
        noun = 'header' if n == 1 else 'headers'
        print(f'verified: {result["tu"]["path"]} ({n} {noun}, evidence sha256 {result["evidence_sha256"]})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
