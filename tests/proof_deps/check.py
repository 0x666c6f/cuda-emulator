"""Bounded CPU verification and unit suite for tools/depfile_evidence.py.

Runs offline parser/ambiguity tests plus one real GNU C++17 -MMD probe with
transitive includes under paths containing spaces."""

import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import check_core, depfile_evidence as de  # noqa: E402

WORK_PARENT = None
SUMMARY_OUT = None


def sha256_bytes(data):
    raw = data if isinstance(data, bytes) else data.encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def make_scratch():
    return tempfile.TemporaryDirectory(dir=WORK_PARENT)


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = de.main([str(a) for a in args])
    return rc, buf.getvalue()


class TestCoreRemainsClean(unittest.TestCase):
    def test_check_core_unaffected(self):
        self.assertEqual(check_core.includes(ROOT), [])
        self.assertEqual(check_core.provenance(ROOT), [])


class TestOfflineParserAndAmbiguity(unittest.TestCase):
    def setUp(self):
        self.tmp = make_scratch()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.proj = self.base / 'proj'
        self.meta = self.base / 'meta'
        self.proj.mkdir()
        self.meta.mkdir()

        self.tu_rel = 'src/unit.cpp'
        self.h1_rel = 'inc/outer.h'
        self.h2_rel = 'inc/sub/inner$1#2.h'
        self.tu_bytes = b'#include "outer.h"\nint f() { return VAL; }\n'
        self.h1_bytes = b'#include "sub/inner$1#2.h"\n'
        self.h2_bytes = b'#define VAL 7\n'

        self.write_proj(self.tu_rel, self.tu_bytes)
        self.write_proj(self.h1_rel, self.h1_bytes)
        self.write_proj(self.h2_rel, self.h2_bytes)

        self.inputs_obj = {
            'schema': de.SCHEMA,
            'tu': {'path': self.tu_rel, 'sha256': sha256_bytes(self.tu_bytes)},
            'headers': [
                {'path': self.h1_rel, 'sha256': sha256_bytes(self.h1_bytes)},
                {'path': self.h2_rel, 'sha256': sha256_bytes(self.h2_bytes)},
            ],
        }
        self.inputs_path = self.meta / 'inputs.json'
        self.inputs_path.write_text(json.dumps(self.inputs_obj), encoding='utf-8')

    def write_proj(self, rel, content):
        dest = self.proj / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        return dest

    def write_dep(self, text, name='unit.o.d'):
        path = self.meta / name
        path.write_bytes(text if isinstance(text, bytes) else text.encode('utf-8'))
        return path

    def assert_refused(self, dep_path, why, **kwargs):
        kwargs.setdefault('root', self.proj)
        with self.assertRaisesRegex(de.Wrong, why):
            de.verify(dep_path, self.inputs_path, **kwargs)

    def test_supported_escapes_continuations_and_deleted_build_target(self):
        dep_text = (
            '/nonexistent_build_after_cleanup/sub\\ dir/unit.o: \\\n'
            f'\t{self.proj}/src/unit.cpp \\\n'
            f'  {self.proj}/inc/outer.h \\\n'
            f'  {self.proj}/inc/sub/inner$$1\\#2.h\n'
        )
        dep = self.write_dep(dep_text)
        res = de.verify(dep, self.inputs_path, root=self.proj, expected_tu=self.tu_rel)
        self.assertEqual(res['schema'], de.EVIDENCE_SCHEMA)
        self.assertEqual(res['tu']['path'], self.tu_rel)
        self.assertEqual([h['path'] for h in res['headers']], [self.h1_rel, self.h2_rel])

        # Zero-header TU is also valid when frozen headers is empty.
        zero_inputs = self.meta / 'zero.json'
        zero_inputs.write_text(json.dumps({
            'schema': de.SCHEMA,
            'tu': self.inputs_obj['tu'],
            'headers': [],
        }), encoding='utf-8')
        zero_dep = self.write_dep(f'unit.o: {self.proj}/src/unit.cpp\n', 'zero.d')
        res_zero = de.verify(zero_dep, zero_inputs, root=self.proj, workdir=self.meta)
        self.assertEqual(res_zero['headers'], [])

    def test_duplicate_aliased_header_spelling_collapses_while_raw_duplicate_refuses(self):
        # Two distinct relative spellings of the same guarded file collapse to one canonical file.
        dep_ok = self.write_dep(
            f'unit.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h '
            f'{self.proj}/src/../inc/outer.h {self.proj}/inc/sub/inner$$1\\#2.h\n',
            'collapse.d',
        )
        res = de.verify(dep_ok, self.inputs_path, root=self.proj, workdir=self.meta)
        self.assertEqual(len(res['headers']), 2)

        # Identical raw prerequisite tokens are never emitted by GCC mkdeps and are refused.
        dep_dup = self.write_dep(
            f'unit.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h {self.proj}/inc/outer.h '
            f'{self.proj}/inc/sub/inner$$1\\#2.h\n',
            'raw_dup.d',
        )
        self.assert_refused(dep_dup, 'duplicate prerequisite token')

    def test_malformed_and_ambiguous_depfile_syntax_refused(self):
        bad_cases = [
            ('empty', b'', 'empty depfile'),
            ('whitespace', b'   \n\t\n', 'recipe line|empty depfile'),
            ('nul', b'a.o: a.cpp\x00\n', 'NUL'),
            ('cr', b'a.o: a.cpp\r\n', 'CR'),
            ('bad_utf8', b'a.o: \xff\xfe.cpp\n', 'not valid UTF-8'),
            ('dangling_cont', b'a.o: a.cpp \\', 'dangling line continuation'),
            ('dangling_cont_nl', b'a.o: a.cpp \\\n', 'dangling line continuation'),
            ('double_bs_eol', b'a.o: a.cpp \\\\\n b.h\n', 'ambiguous trailing backslashes'),
            ('no_colon', b'a.o a.cpp\n', 'missing ":"'),
            ('double_colon', b'a.o:: a.cpp\n', 'multiple ":"'),
            ('extra_colon', b'a.o: a.cpp: b.h\n', 'multiple ":"'),
            ('pattern', b'%.o: a.cpp\n', 'pattern target'),
            ('tilde', b'a.o: ~/unit.cpp\n', 'tilde expansion'),
            ('no_target', b': a.cpp\n', 'one target'),
            ('two_targets', b'a.o b.o: a.cpp\n', 'one target'),
            ('no_prereqs', b'a.o:\n', 'no prerequisites'),
            ('two_rules', f'a.o: {self.proj}/src/unit.cpp\nb.o: {self.proj}/src/unit.cpp\n'.encode(), 'one rule'),
            ('mp_phony_rule', f'a.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h\n{self.proj}/inc/outer.h:\n'.encode(), 'one rule'),
            ('recipe_line', f'a.o: {self.proj}/src/unit.cpp\n\tg++ -c unit.cpp\n'.encode(), 'recipe line'),
            ('make_var_paren', b'a.o: $(ROOT)/src/unit.cpp\n', 'Make variable'),
            ('make_var_plain', b'a.o: $R/src/unit.cpp\n', 'Make variable'),
            ('glob_star', b'a.o: src/unit.cpp inc/*.h\n', 'Make wildcard'),
            ('glob_qmark', b'a.o: src/unit.cpp inc/?.h\n', 'Make wildcard'),
            ('glob_bracket', b'a.o: src/unit.cpp inc/[ab].h\n', 'Make wildcard'),
            ('comment', b'a.o: src/unit.cpp # hidden.h\n', 'comments are not supported'),
            ('semicolon', b'a.o: src/unit.cpp ; echo hi\n', 'Make operator'),
            ('order_only', b'a.o: src/unit.cpp | inc/outer.h\n', 'Make operator'),
            ('assignment', b'DEPS = src/unit.cpp\n', 'Make operator|missing ":"'),
            ('double_quote', b'a.o: "src/unit.cpp"\n', 'ambiguous quote'),
            ('single_quote', b"a.o: 'src/unit.cpp'\n", 'ambiguous quote'),
            ('bad_escape', b'a.o: src/\\tunit.cpp\n', 'backslash escape'),
            ('backslash_path', b'a.o: src\\\\unit.cpp\n', 'backslash escape'),
        ]
        for label, raw, pattern in bad_cases:
            with self.subTest(label):
                dep = self.write_dep(raw, f'bad_{label}.d')
                self.assert_refused(dep, pattern)

    def test_ambiguous_inputs_json_refused(self):
        good_dep = self.write_dep(
            f'unit.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h {self.proj}/inc/sub/inner$$1\\#2.h\n'
        )
        bad_raw = [
            ('dup_key', '{"schema":"' + de.SCHEMA + '","tu":{"path":"src/unit.cpp","sha256":"' + 'a' * 64 + '"},"headers":[],"headers":[]}', 'duplicate field'),
            ('nan_const', '{"schema":NaN}', 'JSON constant'),
            ('bad_json', '{not json', 'not valid JSON'),
        ]
        for label, raw, pattern in bad_raw:
            with self.subTest(label):
                p = self.meta / f'in_{label}.json'
                p.write_text(raw, encoding='utf-8')
                with self.assertRaisesRegex(de.Wrong, pattern):
                    de.verify(good_dep, p, root=self.proj)

        def mutate_inputs(fn):
            data = copy.deepcopy(self.inputs_obj)
            fn(data)
            p = self.meta / 'mut_inputs.json'
            p.write_text(json.dumps(data), encoding='utf-8')
            return p

        structured_bad = [
            ('wrong_schema', lambda d: d.update(schema='other/1'), 'unsupported schema'),
            ('extra_top_key', lambda d: d.update(extra=1), 'has fields'),
            ('extra_header_key', lambda d: d['headers'][0].update(role='header'), 'has fields'),
            ('bad_sha_upper', lambda d: d['tu'].update(sha256='A' * 64), 'invalid sha256'),
            ('bad_sha_short', lambda d: d['tu'].update(sha256='0' * 63), 'invalid sha256'),
            ('dup_header_path', lambda d: d['headers'].append(dict(d['headers'][0])), 'duplicate header path'),
            ('tu_as_header', lambda d: d['headers'].append(dict(d['tu'])), 'repeats TU path'),
            ('leading_slash', lambda d: d['headers'][0].update(path='/inc/outer.h'), 'non-canonical path'),
            ('trailing_slash', lambda d: d['headers'][0].update(path='inc/outer.h/'), 'non-canonical path'),
            ('dot_segment', lambda d: d['headers'][0].update(path='./inc/outer.h'), 'non-canonical path'),
            ('dotdot_segment', lambda d: d['headers'][0].update(path='inc/../inc/outer.h'), 'non-canonical path'),
            ('empty_segment', lambda d: d['headers'][0].update(path='inc//outer.h'), 'non-canonical path'),
            ('backslash', lambda d: d['headers'][0].update(path='inc\\outer.h'), 'backslash in path'),
        ]
        for label, fn, pattern in structured_bad:
            with self.subTest(label):
                bad_in = mutate_inputs(fn)
                with self.assertRaisesRegex(de.Wrong, pattern):
                    de.verify(good_dep, bad_in, root=self.proj)

    def test_changed_tu_and_repeated_cli_options(self):
        dep = self.write_dep('unit.o: src/unit.cpp inc/outer.h inc/sub/inner$$1\\#2.h\n')
        self.write_proj(self.tu_rel, self.tu_bytes + b'// edited\n')
        self.assert_refused(dep, 'digest mismatch for TU', workdir=self.proj)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
            run_cli(dep, '--inputs', self.inputs_path, '--root', self.proj, '--root', self.base)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn('repeated option --root', errors.getvalue())

    def test_symlinks_and_collisions_refused(self):
        good_dep = self.write_dep(
            f'unit.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h {self.proj}/inc/sub/inner$$1\\#2.h\n'
        )
        # Symlinked root
        sym_root = self.base / 'sym_root'
        sym_root.symlink_to(self.proj)
        with self.assertRaisesRegex(de.Wrong, 'symlink refused'):
            de.verify(good_dep, self.inputs_path, root=sym_root)

        # Symlinked depfile
        sym_dep = self.base / 'sym.d'
        sym_dep.symlink_to(good_dep)
        with self.assertRaisesRegex(de.Wrong, 'symlink refused'):
            de.verify(sym_dep, self.inputs_path, root=self.proj)

        # Symlinked header inside project
        real_h = self.proj / self.h1_rel
        saved = self.base / 'saved_outer.h'
        shutil.move(real_h, saved)
        real_h.symlink_to(saved)
        try:
            self.assert_refused(good_dep, 'symlink refused')
        finally:
            real_h.unlink()
            shutil.move(saved, real_h)

        # Target colliding with TU
        bad_target = self.write_dep(
            f'{self.proj}/src/unit.cpp: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h {self.proj}/inc/sub/inner$$1\\#2.h\n',
            'collide.d',
        )
        self.assert_refused(bad_target, 'target collides')

        # Target mismatch when --target is passed
        self.assert_refused(good_dep, 'requires --workdir')
        self.assert_refused(good_dep, 'does not match --target', workdir=self.meta, expected_target=self.base / 'other.o')
        os.link(real_h, self.meta / 'unit.o')
        self.assert_refused(good_dep, 'target collides', workdir=self.meta)

        # TU repeated in header prerequisites
        tu_twice = self.write_dep(
            f'unit.o: {self.proj}/src/unit.cpp {self.proj}/inc/outer.h '
            f'{self.proj}/inc/sub/inner$$1\\#2.h {self.proj}/src/../src/unit.cpp\n',
            'tu_twice.d',
        )
        self.assert_refused(tu_twice, 'appears again as a header')


class TestGnuMmdSpaceProbe(unittest.TestCase):
    """Real small GNU C++17 -MMD compile probe with transitive includes under space paths."""

    def test_real_gnu_mmd_transitive_space_probe_and_falsifiers(self):
        scratch = contextlib.nullcontext(WORK_PARENT / 'retained') if WORK_PARENT else make_scratch()
        with scratch as tmp_name:
            work = Path(tmp_name)
            proj = work / 'project root' / 'with spaces'
            build = work / 'build dir' / 'with spaces'
            tmp_env_dir = work / 'tmp dir'
            for folder in (proj, build, tmp_env_dir):
                folder.mkdir(parents=True)

            tu_rel = 'src with spaces/probe unit.cpp'
            outer_rel = 'inc with spaces/outer header.h'
            inner_rel = 'inc with spaces/nested space/inner leaf.h'
            common_rel = 'shared space/common defs.h'
            decoy_rel = 'inc with spaces/unused decoy.h'
            shadow_rel = 'shadow space/outer header.h'

            files = {
                common_rel: (
                    b'#ifndef PROOF_DEPS_COMMON_DEFS_H\n'
                    b'#define PROOF_DEPS_COMMON_DEFS_H\n'
                    b'#include <cstdint>\n'
                    b'constexpr std::uint32_t kSeedBias = 19u;\n'
                    b'#endif\n'
                ),
                inner_rel: (
                    b'#ifndef PROOF_DEPS_INNER_LEAF_H\n'
                    b'#define PROOF_DEPS_INNER_LEAF_H\n'
                    b'#include <cstddef>\n'
                    b'#include "../../shared space/common defs.h"\n'
                    b'constexpr std::uint32_t inner_step(std::size_t n) {\n'
                    b'  return static_cast<std::uint32_t>(n * 3u) + kSeedBias;\n'
                    b'}\n'
                    b'#endif\n'
                ),
                outer_rel: (
                    b'#ifndef PROOF_DEPS_OUTER_HEADER_H\n'
                    b'#define PROOF_DEPS_OUTER_HEADER_H\n'
                    b'#include "nested space/inner leaf.h"\n'
                    b'#include "../shared space/common defs.h"\n'
                    b'constexpr std::uint32_t outer_eval() { return inner_step(7u) ^ kSeedBias; }\n'
                    b'#endif\n'
                ),
                tu_rel: (
                    b'#include <cstdint>\n'
                    b'#include "outer header.h"\n'
                    b'std::uint32_t probe_entry() { return outer_eval(); }\n'
                ),
                decoy_rel: b'#define UNUSED_DECOY 1\n',
                shadow_rel: b'#error "shadow header must not be selected"\n',
            }
            for rel, content in files.items():
                dest = proj / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)

            frozen = {
                'schema': de.SCHEMA,
                'tu': {'path': tu_rel, 'sha256': sha256_bytes(files[tu_rel])},
                'headers': [
                    {'path': common_rel, 'sha256': sha256_bytes(files[common_rel])},
                    {'path': inner_rel, 'sha256': sha256_bytes(files[inner_rel])},
                    {'path': outer_rel, 'sha256': sha256_bytes(files[outer_rel])},
                ],
            }
            inputs_file = work / 'frozen inputs.json'
            inputs_file.write_text(json.dumps(frozen, indent=2), encoding='utf-8')

            obj_out = build / 'probe unit.o'
            dep_out = build / 'probe unit.o.d'
            env = {
                'PATH': '/usr/bin:/bin',
                'TMPDIR': str(tmp_env_dir),
                'CUDA_VISIBLE_DEVICES': '',
                'MAKEFLAGS': '-j1',
                'OMP_NUM_THREADS': '1',
                'LC_ALL': 'C',
            }
            cmd = [
                'g++',
                '-std=c++17',
                '-O0',
                '-Wall',
                '-Wextra',
                '-Werror',
                '-MMD',
                '-MF',
                str(dep_out),
                '-I',
                str(proj / 'inc with spaces'),
                '-c',
                str(proj / tu_rel),
                '-o',
                str(obj_out),
            ]
            proc = subprocess.run(cmd, cwd=build, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(obj_out.is_file())
            self.assertTrue(dep_out.is_file())

            raw_dep = dep_out.read_text(encoding='utf-8')
            # Confirm GNU -MMD emitted escaped spaces, transitive headers, and omitted system headers.
            self.assertIn('\\ ', raw_dep)
            self.assertIn('inner\\ leaf.h', raw_dep)
            self.assertIn('common\\ defs.h', raw_dep)
            self.assertNotIn('/usr/include', raw_dep)

            rc, out = run_cli(
                dep_out,
                '--inputs',
                inputs_file,
                '--root',
                proj,
                '--tu',
                tu_rel,
                '--target',
                obj_out,
                '--json',
            )
            self.assertEqual(rc, 0, out)
            parsed = json.loads(out)
            self.assertEqual(parsed['schema'], de.EVIDENCE_SCHEMA)
            self.assertEqual(parsed['tu']['path'], tu_rel)
            self.assertEqual([h['path'] for h in parsed['headers']], sorted([common_rel, inner_rel, outer_rel]))
            self.assertEqual(parsed['scope'], 'project_non_system_headers_only')

            # Relative depfile check: requires --workdir, passes with --workdir.
            rel_dep = work / 'relative.d'
            rel_rule = (
                'probe\\ unit.o: '
                + ' '.join(
                    os.path.relpath(proj / p, build).replace(' ', '\\ ')
                    for p in (tu_rel, outer_rel, inner_rel, common_rel)
                )
                + '\n'
            )
            rel_dep.write_text(rel_rule, encoding='utf-8')
            rc_no_wd, out_no_wd = run_cli(rel_dep, '--inputs', inputs_file, '--root', proj)
            self.assertEqual(rc_no_wd, 1)
            self.assertIn('requires --workdir', out_no_wd)

            rc_wd, out_wd = run_cli(rel_dep, '--inputs', inputs_file, '--root', proj, '--workdir', build, '--target', obj_out)
            self.assertEqual(rc_wd, 0, out_wd)
            self.assertIn('verified:', out_wd)

            # Named disjoint roots check (app + shared), and refusal on mixed/overlapping roots.
            named_inputs = work / 'named_inputs.json'
            named_inputs.write_text(json.dumps({
                'schema': de.SCHEMA,
                'tu': {'path': f'src/{tu_rel.split("/", 1)[1]}', 'sha256': sha256_bytes(files[tu_rel])},
                'headers': [
                    {'path': f'inc/{outer_rel.split("/", 1)[1]}', 'sha256': sha256_bytes(files[outer_rel])},
                    {'path': f'inc/{inner_rel.split("/", 1)[1]}', 'sha256': sha256_bytes(files[inner_rel])},
                    {'path': f'shared/{common_rel.split("/", 1)[1]}', 'sha256': sha256_bytes(files[common_rel])},
                ],
            }), encoding='utf-8')
            rc_named, out_named = run_cli(
                dep_out,
                '--inputs',
                named_inputs,
                '--named-root',
                f'src={proj / "src with spaces"}',
                '--named-root',
                f'inc={proj / "inc with spaces"}',
                '--named-root',
                f'shared={proj / "shared space"}',
            )
            self.assertEqual(rc_named, 0, out_named)

            rc_overlap, out_overlap = run_cli(
                dep_out,
                '--inputs',
                named_inputs,
                '--named-root',
                f'all={proj}',
                '--named-root',
                f'inc={proj / "inc with spaces"}',
            )
            self.assertEqual(rc_overlap, 1)
            self.assertIn('overlapping project roots', out_overlap)

            # Negative 1: Missing header from depfile (expected list includes unused decoy.h).
            missing_in = work / 'missing_header.json'
            with_decoy = copy.deepcopy(frozen)
            with_decoy['headers'].append({'path': decoy_rel, 'sha256': sha256_bytes(files[decoy_rel])})
            missing_in.write_text(json.dumps(with_decoy), encoding='utf-8')
            rc_m, out_m = run_cli(dep_out, '--inputs', missing_in, '--root', proj)
            self.assertEqual(rc_m, 1)
            self.assertIn('missing expected header(s) from depfile: inc with spaces/unused decoy.h', out_m)

            # Negative 2: Extra header in depfile (frozen list omits transitive inner leaf.h).
            extra_in = work / 'extra_header.json'
            without_inner = copy.deepcopy(frozen)
            without_inner['headers'] = [h for h in without_inner['headers'] if h['path'] != inner_rel]
            extra_in.write_text(json.dumps(without_inner), encoding='utf-8')
            rc_e, out_e = run_cli(dep_out, '--inputs', extra_in, '--root', proj)
            self.assertEqual(rc_e, 1)
            self.assertIn('extra header(s) in depfile: inc with spaces/nested space/inner leaf.h', out_e)

            # Negative 3: Shadowed header path with identical basename ('outer header.h' under shadow space/).
            shadow_in = work / 'shadow_header.json'
            with_shadow = copy.deepcopy(frozen)
            for h in with_shadow['headers']:
                if h['path'] == outer_rel:
                    h['path'] = shadow_rel
                    h['sha256'] = sha256_bytes(files[shadow_rel])
            shadow_in.write_text(json.dumps(with_shadow), encoding='utf-8')
            rc_s, out_s = run_cli(dep_out, '--inputs', shadow_in, '--root', proj)
            self.assertEqual(rc_s, 1)
            self.assertIn('missing expected header(s) from depfile: shadow space/outer header.h', out_s)

            # Negative 4: Changed transitive header bytes on disk after compilation.
            inner_disk = proj / inner_rel
            changed = files[inner_rel].replace(b'n * 3u', b'n * 4u')
            self.assertNotEqual(changed, files[inner_rel])
            inner_disk.write_bytes(changed)
            try:
                rc_c, out_c = run_cli(dep_out, '--inputs', inputs_file, '--root', proj)
                self.assertEqual(rc_c, 1)
                self.assertIn(f'digest mismatch for header {inner_rel}', out_c)
            finally:
                inner_disk.write_bytes(files[inner_rel])

            # Negative 5: Missing transitive header on disk after compilation.
            inner_disk.unlink()
            try:
                rc_d, out_d = run_cli(dep_out, '--inputs', inputs_file, '--root', proj)
                self.assertEqual(rc_d, 1)
                self.assertIn('missing regular file', out_d)
            finally:
                inner_disk.write_bytes(files[inner_rel])

            # Negative 6: Outside-root prerequisite (e.g. unpinned -MD system header or external -I path).
            outside_hdr = work / 'outside.h'
            outside_hdr.write_bytes(b'#define OUTSIDE 1\n')
            outside_dep = work / 'outside.d'
            outside_dep.write_text(raw_dep.rstrip('\n') + ' ' + str(outside_hdr).replace(' ', '\\ ') + '\n', encoding='utf-8')
            rc_o, out_o = run_cli(outside_dep, '--inputs', inputs_file, '--root', proj)
            self.assertEqual(rc_o, 1)
            self.assertIn('outside project root', out_o)

            # Negative 7: Swapped first prerequisite (header before TU).
            swapped_dep = work / 'swapped.d'
            swapped = [proj / rel for rel in (outer_rel, tu_rel, inner_rel, common_rel)]

            def escaped(path):
                return str(path).replace(' ', '\\ ')

            swapped_dep.write_text(
                escaped(obj_out) + ': ' + ' '.join(map(escaped, swapped)) + '\n',
                encoding='utf-8',
            )
            rc_sw, out_sw = run_cli(swapped_dep, '--inputs', inputs_file, '--root', proj)
            self.assertEqual(rc_sw, 1)
            self.assertIn('first prerequisite must be TU', out_sw)

            if SUMMARY_OUT is not None:
                SUMMARY_OUT.write_text(json.dumps({
                    'compiler_cmd': cmd,
                    'raw_depfile': raw_dep,
                    'evidence': parsed,
                }, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def main(argv=None):
    global WORK_PARENT, SUMMARY_OUT
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) > 1:
        raise SystemExit('usage: python3 tests/proof_deps/check.py [NEW_DIRECTORY]')
    if args:
        out_dir = Path(args[0]).resolve()
        if out_dir.exists():
            raise SystemExit(f'refused: output directory already exists: {out_dir}')
        out_dir.mkdir(parents=True)
        WORK_PARENT = out_dir
        SUMMARY_OUT = out_dir / 'probe_summary.json'

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
