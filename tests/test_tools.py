import shutil, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import check_core  # noqa: E402


class Core(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / 'tree'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('.git', 'build'))

    def wrong(self):
        return '\n'.join(check_core.includes(self.root) + check_core.provenance(self.root))

    def edit(self, name, old, new):
        t = (self.root / name).read_text()
        self.assertIn(old, t)
        (self.root / name).write_text(t.replace(old, new, 1))

    def test_as_it_is(self):
        self.assertEqual(self.wrong(), '')

    def test_includes_of_a_consumer(self):
        for line in ('#include "common.cuh"', '#include "../adapters/sparkplug/cuda_emu.h"', '#include <cuda.h>', '#  include <sparkplug_cuda.h> // x'):
            with self.subTest(line):
                before = (self.root / 'emu/cuda_emu.h').read_text()
                (self.root / 'emu/cuda_emu.h').write_text(line + '\n' + before)
                self.assertIn('not of the core', self.wrong())
                (self.root / 'emu/cuda_emu.h').write_text(before)

    def test_a_build_with_the_adapter(self):
        self.edit('CMakeLists.txt', 'emu/api.cpp', 'emu/api.cpp adapters/sparkplug/runtime.cpp')
        self.assertIn('names adapters', self.wrong())

    def test_sources(self):
        self.edit('emu/arith.h', 'a * b', 'b * a')
        (self.root / 'emu/new.h').write_text('')
        (self.root / 'LICENSES/BSD-3-Clause-CUTLASS.txt').unlink()
        (self.root / 'adapters/sparkplug/source.commit').write_text('0' * 40)
        for what in ('emu/arith.h is not the upstream', 'emu/new.h has no source', 'CUTLASS', 'source.commit'):
            self.assertIn(what, self.wrong())


if __name__ == '__main__':
    unittest.main()
