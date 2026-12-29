"""falsify.py: faults put into a copy of emu/texture.cpp, one at a time. Each must change a case of golden.txt or,
for the faults of maxAnisotropy and of copies, of aniso.txt, copies.txt, aniso_mixed.txt,
aniso_mixed_cube.txt and zero_weight.txt.

Not part of CTest: it builds the emulator once for each fault. Needs GNU C++."""
import subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check import OTHER_KIND, differing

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
    ('signed bytes are widened without the third step', '(sum >> (digits + 4)) * (1 << (digits - 4))', '0'),
    ('32-bit integers are rounded between levels', 'n == 32 ? 0 : 128', '128'),
    ('a border rounds a tie up', 'ceil(floor(a * one * 16) / 16 - a - 0.5)', 'floor(floor(a * one * 16) / 16 - a + 0.5)'),
    ('a border of FP16 is rounded to nearest', '((a - 0x38000000u) >> 13)', '((a - 0x38000000u + 0x1000u) >> 13)'),
    ('a derivative is scaled without its 7/8', 'uint32_t eighths = 7;', 'uint32_t eighths = 0;'),
    ('the sum of two derivatives counts fully', 'v[0] * 11 / 16', 'v[0] * 12 / 16'),
    ('a negative layer is the first', 'std::min(uint32_t(layer), layers - 1)', 'std::max(0, std::min(layer, int32_t(layers) - 1))'),
    ('a mipmap level is cut', 'uint32_t(at + 128) >> 8', 'uint32_t(at) >> 8'),
    ('the bias counts for a read without a level', 'if (r.detail != Detail::Base) at = biased', 'at = biased'),
    ('tex1D does not see the border above it', 'axis(1, l.height, y), z, whole', 'r.shape == Shape::D1 ? Axis{{0, 0}, 0} : axis(1, l.height, y), z, whole'),
    ('groups are added in digits of base 2', '+ guard + digits + bias) & ~3)', '+ guard + digits + bias))'),
    ('a shifted group is cut toward zero', 'return down >= 0 ? v >> std::min(down, 63)', 'return down >= 0 ? (v < 0 ? -(-v >> std::min(down, 63)) : v >> std::min(down, 63))'),
    ('all groups are added at once', 'first + (fours ? 4 : 2)', 'first + 99'),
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
ANISO_FAULTS = [
    ('maxAnisotropy only counts for derivatives', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization)', 'if (true)'),
    ('disableTrilinearOptimization is not looked at', 'd.maxAnisotropy < 2 || d.disableTrilinearOptimization', 'd.maxAnisotropy < 2'),
    ('a value over 16 is refused', 'if (!object || !resource || !d ||', 'if (!object || !resource || !d || d->maxAnisotropy > 16 ||'),
    ('a value over 16 is none', 'if (d.maxAnisotropy < 2 ||', 'if (d.maxAnisotropy < 2 || d.maxAnisotropy > 16 ||'),
    ('a value of 2^31 is negative', 'if (d.maxAnisotropy < 2 ||', 'if (int(d.maxAnisotropy) < 2 ||'),
    ('the object gives back the value that it uses', '*texture = t->desc;', '*texture = t->desc, texture->maxAnisotropy = std::min(texture->maxAnisotropy, 16u);'),
    ('4 is of the class of 2', 'd.maxAnisotropy < 4 ? 0', 'd.maxAnisotropy < 5 ? 0'),
    ('8 is of the class of 4', 'd.maxAnisotropy < 8 ? 1', 'd.maxAnisotropy < 9 ? 1'),
    ('the bias is cut before the start of the step is taken off', 'in_256ths(bias - start[kind]) + first[kind]', 'in_256ths(bias)'),
    ('a step begins at a seventh', '1.0f / 6', '1.0f / 7'),
    ('a point filter between levels has no start of a step', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization)', 'if (d.maxAnisotropy < 2 || d.disableTrilinearOptimization || d.mipmapFilterMode != cudaFilterModeLinear)'),
    ('a bias that is NaN is 0', 'd.mipmapLevelBias != d.mipmapLevelBias ? 16', 'd.mipmapLevelBias != d.mipmapLevelBias ? 0'),
    ('a volume takes several samples', 'r.shape != Shape::D3 && r.shape != Shape::Layered1', 'r.shape != Shape::Layered1'),
    ('an array without levels gives one sample', 'if (r.detail == Detail::Gradient && t.desc.maxAnisotropy > 1 &&', 'if (r.detail == Detail::Gradient && t.desc.maxAnisotropy > 1 && t.levels.size() > 1 &&'),
    ('a step ends at 7/8', ', 0), 256);\n}', ', 0), 224);\n}'),
]
COPY_FAULTS = [
    ('x of the memory counts bytes', 'o.y * s->pitch + o.x * unit;\n    // CUDA', 'o.y * s->pitch + o.x;\n    // CUDA'),
    ('a short pitch is taken', 'm.pitch < o.x * unit + row', 'm.pitch < row'),
    ('a short pitch has one error', '(rows && m.pitch < p->extent.width) || ', ''),
    ('few rows of a slice have one error', ' || (slices && m.ysize < p->extent.height)', ''),
    ('few rows of a slice are taken', 'm.ysize < o.y + p->extent.height', 'm.ysize < p->extent.height'),
    ('no pitch is the width alone', 'm.pitch = o.x * unit + row', 'm.pitch = row'),
    ('no rows is the height alone', 'm.ysize = o.y + p->extent.height', 'm.ysize = p->extent.height'),
    ('layers of lines are ysize rows apart on the device', 's->slice = m.pitch;\n    return', ';\n    return'),
]
MIXED_FAULTS = [
    ('an area over 2^32 counts', 'std::min(square, 0x1p32 - 0x1p22)', 'square'),
    ('the next level has the row of the first', 'row_of(f.ratio ? f.ratio + int32_t(next) - 256 : 0, f.to, next, 0)', 'row_of(f.ratio, f.to, next, 0)'),
    ('the steps are not longer between levels', 'row_of(f.ratio, f.to, 256 - next, next)', 'row_of(f.ratio, f.to, 256 - next, 0)'),
    ('the limit is not cut to sixteenths of a level', '{256, 512, 656, 768, 848, 912, 912, 1024}', '{256, 512, 662, 768, 850, 918, 918, 1024}'),
    ('a sum of opposite derivatives has the other direction', 'lb >= la ? both(b, a, -1)', 'lb > la ? both(b, a, -1)'),
    ('ties of the weights go up in both halves', '* share + 127 + half) >> 8', '* share + 128) >> 8'),
    ('sRGB samples are added across levels', 'while (fours && groups', 'while (false && groups'),
    ('sRGB samples keep digits under 2^-22', 'if (fours) next = std::max(next, -22);', ''),
    ('several samples have the weights of one', 'int kDigits = 8, kDigitsOfMany = 10', 'int kDigits = 8, kDigitsOfMany = 9'),
    ('a coordinate is not folded', 'v = isinf(x) ? 0 : fmod(v, 2.0);', 'v = isinf(x) ? 0 : v;'),
    ('the address mode of x is that of y', 'axis_of(on[0], side[0], mode_of(t, 0))', 'axis_of(on[0], side[0], mode_of(t, 1))'),
    ('steps are rounded toward zero', 'const int32_t step = to.at[i] * stretch >> 6;', 'const int32_t step = to.at[i] * stretch / 64;'),
]
CUBE_FAULTS = [
    ('the samples are on the opposite face', 'cube ? layer * 6 + c.face : layer', 'cube ? layer * 6 + (c.face ^ 1) : layer'),
    ('a sample over an edge stays on the first face', 'layer * 6 + at.face, w[i]', 'layer * 6 + face, w[i]'),
    ('the two mipmap levels are swapped', '(at + 128) >> 8) + i]', '(at + 128) >> 8) + (next ? 1 - i : 0)]'),
    ('derivatives that leave the face make a row', 'if (one.face != from.face || two.face != from.face)', 'if (false)'),
    ('only the first row of the next face is read', 'in = n - 1 - 2 * past;', 'in = n - 1;'),
    ('a sample far over a corner is not moved back', 'if (p->i >= n) *p = {n - 1, 255};', ''),
    ('a sample moved back to a corner has its full weight', '{n - 1, 255}', '{n - 1, 256}'),
    ('a row stops at the edge of its face', 'cube && linear && t.desc.seamlessCubemap;', 'false;'),
    ('every layer is the first', 'layer_of(r.layer, l.depth / 6) : r.shape == Shape::Layered2', '0 : r.shape == Shape::Layered2'),
]
ZERO_FAULTS = [
    ('a number with a weight of zero leaves a zero negative', 'if (exp || (half && frac)) negative = false;', ''),
    ('a negative zero with a weight of zero makes a zero positive', 'if (exp || (half && frac)) negative = false;', 'negative = false;'),
    ('a subnormal of FP16 with a weight of zero is a zero', 'if (exp || (half && frac)) negative = false;', 'if (exp) negative = false;'),
    ('a NaN at a corner is left out with its weight', ', g.at[i].there = whole > 0;', ';'),
]
FLAGS = '-std=c++17 -O1 -w -ffp-contract=off -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -pthread'.split()


def build(out, texture, objects):
    subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', str(texture), *map(str, objects), '-o', str(out)], check=True)


def main():
    golden = [(Path(__file__).parent / name).read_text().split() for name in ('golden.txt', 'aniso.txt', 'copies.txt', 'aniso_mixed.txt', 'aniso_mixed_cube.txt', 'zero_weight.txt')]
    source = (ROOT / 'emu/texture.cpp').read_text()
    sets = (FAULTS, ANISO_FAULTS, COPY_FAULTS, MIXED_FAULTS, CUBE_FAULTS, ZERO_FAULTS)
    all_faults = [(which, *fault) for which, faults in enumerate(sets) for fault in faults]
    programs = ('reads', 'aniso', 'copies', 'mixed', 'mixed_cube', 'zero')
    defines = {'aniso': ['-DTEXTURE_ANISO'], 'copies': ['-DTEXTURE_COPIES'], 'mixed': ['-DTEXTURE_MIXED'],
               'mixed_cube': ['-DTEXTURE_MIXED_CUBE'], 'zero': ['-DTEXTURE_ZERO']}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        parts = [(name, 'tests/texture/emulator.cpp') for name in programs] + [('core', 'emu/cuda_emu.cpp'), ('api', 'emu/api.cpp'), ('runtime', 'emu/runtime_core.cpp')]
        for name, path in parts:
            subprocess.run(['g++', *FLAGS, f'-I{ROOT}/emu', f'-I{ROOT}/emu/include', *defines.get(name, []), '-c', str(ROOT / path), '-o', str(d / f'{name}.o')], check=True)

        def one(k):
            which, name, old, new = (-1 - k, 'no fault', '', '') if k < 0 else all_faults[k]
            if k >= 0 and source.count(old) != 1:
                return f'{name}: its place is not in the source once', False
            f = d / f'fault{k}.cpp'
            f.write_text(source.replace(old, new) if k >= 0 else source)
            build(d / f'run{k}', f, [d / f'{n}.o' for n in (programs[which], 'core', 'api', 'runtime')])
            run = subprocess.run([str(d / f'run{k}')], capture_output=True, text=True)
            lines = run.stdout.splitlines()
            if run.returncode or len(lines) != len(golden[which]):
                return f'{name}: the program stops', k >= 0
            rejected = {n for n, line in enumerate(lines) if line.endswith(' rejected')}
            if which == 2:
                rejected = {n for n, line in enumerate(lines) if line.split(' ')[1] in OTHER_KIND}
            wrong = len(differing(lines, golden[which], (0, 2, 1, 1, 1, 1)[which]) - rejected)
            return f'{name}: {wrong} cases', (wrong == 0) == (k < 0)

        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(one, range(-len(sets), len(all_faults))))
    for text, fine in results:
        print('ok  ' if fine else 'BAD ', text)
    return 0 if all(fine for _, fine in results) else 1


if __name__ == '__main__':
    sys.exit(main())
