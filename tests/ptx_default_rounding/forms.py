# SPDX-License-Identifier: Apache-2.0
"""Generate one independent output register for each default-rounding form."""
import argparse


def forms():
    for op in ('add', 'sub', 'mul'):
        for ty, constraint, bits, modifiers in (
            ('f32', 'f', 32, ('', '.ftz', '.sat', '.ftz.sat')),
            ('f64', 'd', 64, ('',)),
            ('f32x2', 'l', 64, ('', '.ftz')),
        ):
            for mod in modifiers:
                yield f'{op}{mod}.{ty}', constraint, bits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mutate', action='store_true', help='replace the first add with sub')
    args = parser.parse_args()
    for i, (op, c, bits) in enumerate(forms()):
        if args.mutate and i == 0:
            op = 'sub.f32'
        reg = {'f': 'float', 'd': 'double', 'l': 'unsigned long long'}[c]
        member = {'f': 'scalar', 'd': 'wide', 'l': 'packed'}[c]
        print(f'''{{
  const auto left = as<{reg}>(uint{bits}_t(in[0].{member}));
  const auto right = as<{reg}>(uint{bits}_t(in[1].{member}));
  {reg} out;
  asm volatile("{op} %0, %1, %2;" : "={c}"(out) : "{c}"(left), "{c}"(right));
  dst[pos++] = as<uint{bits}_t>(out);
}}''')
