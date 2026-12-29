"""falsify.py: faults put into a copy of emu/texture.cpp, one at a time. Each must change a case of golden.txt.

Not part of CTest: it builds the emulator once for each fault. Needs GNU C++."""
import subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check import differing

ROOT = Path(__file__).resolve().parents[2]
FAULTS = [
    ('a texel keeps three bits more, not four', 'curve ? 0 : 4', 'curve ? 0 : 3'),
    ('a coordinate keeps one bit more', 'return n > 8192 ? 22 : 21', 'return n > 8192 ? 23 : 22'),
    ('a coordinate of a large side keeps 21 bits', 'return n > 8192 ? 22 : 21', 'return 21'),
    ('a weight is cut, not rounded', 'v * 256 - 127.5', 'v * 256 - 128'),
    ('the first half of a plane rounds a tie up', '(x0 * ky + 127) >> 8', '(x0 * ky + 128) >> 8'),
    ('the second half of a volume rounds a tie up', '(whole * z.weight + 127) >> 8', '(whole * z.weight + 128) >> 8'),
    ('a NaN with a rounded weight of zero is left out', 'if (!g.at[i].there) continue;', 'if (!g.at[i].weight) continue;'),
    ('a NaN of FP16 has the bits of FP32', 'half ? 0x7FFFE000u : 0x7FFFFFFFu', '0x7FFFFFFFu'),
    ('signed bytes are widened without the third step', '(sum >> 12) * 16', '0'),
    ('32-bit integers are rounded between levels', 'n == 32 ? 0 : 128', '128'),
    ('a border rounds a tie up', 'ceil(floor(a * one * 16) / 16 - a - 0.5)', 'floor(floor(a * one * 16) / 16 - a + 0.5)'),
    ('a border of FP16 is rounded to nearest', '((a - 0x38000000u) >> 13)', '((a - 0x38000000u + 0x1000u) >> 13)'),
    ('a derivative is scaled without its 7/8', 'uint32_t eighths = 7;', 'uint32_t eighths = 0;'),
    ('the sum of two derivatives counts fully', 'v[0] * 11 / 16', 'v[0] * 12 / 16'),
    ('a negative layer is the first', 'std::min(uint32_t(layer), layers - 1)', 'std::max(0, std::min(layer, int32_t(layers) - 1))'),
    ('a mipmap level is cut', 'uint32_t(at + 128) >> 8', 'uint32_t(at) >> 8'),
    ('the bias counts for a read without a level', 'if (r.detail != Detail::Base) at +=', 'at +='),
    ('tex1D does not see the border above it', 'axis(1, l.height, y), z, whole', 'r.shape == Shape::D1 ? Axis{{0, 0}, 0} : axis(1, l.height, y), z, whole'),
    ('groups are added in digits of base 2', '+ guard + 8 + bias) & ~3)', '+ guard + 8 + bias))'),
    ('a shifted group is cut toward zero', 'return down >= 0 ? v >> std::min(down, 63)', 'return down >= 0 ? (v < 0 ? -(-v >> std::min(down, 63)) : v >> std::min(down, 63))'),
    ('all groups are added at once', 'two < groups.size(); two += 2', 'two < 1; two += 2'),
    ('sRGB codes keep the digits of their value', '? 0 : 4, bias', '? 4 : 4, bias'),
    ('sRGB codes below a power of two have its exponent', 'return 1;\n  return 0;', 'return 0;\n  return 0;'),
    ('a sum of derivatives has no digit to spare', 'unit(large, digits));\n  const double sum', 'unit(large, digits - 1));\n  const double sum'),
    ('the smallest part of a move does not count', 'cut_to(v[2] / 4, unit(middle, 9))', '0'),
    ('a volume takes its derivatives as they are', 'move24(at[k + 1][i], at[0][i])', '(k ? r.dy : r.dx)[i]'),
    ('a direction is divided exactly', 'at[i] * r;', 'at[i] / (1 / r);'),
    ('a tie of a direction goes to x', 'if (a[2] >= a[0] && a[2] >= a[1])', 'if (a[2] > a[0] && a[2] > a[1])'),
    ('the corner of a cube is lost', 'i == 3 - missing ? w[missing] - 2 * beside : beside', '0'),
    ('the rest at a corner goes to a neighbor', 'i == 3 - missing ?', 'i == (missing ^ 1) ?'),
    ('seamless is off', 'if (linear && t.desc.seamlessCubemap)', 'if (false)'),
    ('a move over an edge has its sum candidates', 'level_of(move[0], move[1], one_face)', 'level_of(move[0], move[1], true)'),
    ('the opposite face is as near as the same', 'to.face != from.face ? l.width : 0', 'to.face != from.face ? 0 : 0'),
    ('gather begins at another corner', '{{0, 1}, {1, 1}, {1, 0}, {0, 0}}', '{{0, 0}, {1, 0}, {1, 1}, {0, 1}}'),
]
FLAGS = '-std=c++17 -O1 -w -ffp-contract=off -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -pthread'.split()


def build(out, texture, objects):
    subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', str(texture), *map(str, objects), '-o', str(out)], check=True)


def main():
    golden = (Path(__file__).parent / 'golden.txt').read_text().split()
    source = (ROOT / 'emu/texture.cpp').read_text()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        parts = [('main', 'tests/texture/emulator.cpp'), ('core', 'emu/cuda_emu.cpp'), ('api', 'emu/api.cpp')]
        for name, path in parts:
            subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', '-c', str(ROOT / path), '-o', str(d / f'{name}.o')], check=True)

        def one(k):
            name, old, new = ('no fault', '', '') if k < 0 else FAULTS[k]
            if k >= 0 and source.count(old) != 1:
                return f'{name}: its place is not in the source once', False
            f = d / f'fault{k}.cpp'
            f.write_text(source.replace(old, new) if k >= 0 else source)
            build(d / f'run{k}', f, [d / f'{n}.o' for n, _ in parts])
            run = subprocess.run([str(d / f'run{k}')], capture_output=True, text=True)
            wrong = len(differing(run.stdout.splitlines(), golden))
            return f'{name}: {wrong} cases', (wrong == 0) == (k < 0)

        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(one, range(-1, len(FAULTS))))
    for text, fine in results:
        print('ok  ' if fine else 'BAD ', text)
    return 0 if all(fine for _, fine in results) else 1


if __name__ == '__main__':
    sys.exit(main())
