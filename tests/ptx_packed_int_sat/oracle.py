# SPDX-License-Identifier: Apache-2.0
def expected(index, forms, mutant):
    a = ((index * 40503 + 17) & 65535) << 16 | index
    b = ((index * 16927 + 43981) & 65535) << 16 | ((index << 8) | (index >> 8)) & 65535
    results = []
    for i, form in enumerate(forms):
        op, _, ty = form.split('.')
        width = int(ty[1:].split('x')[0])
        modulus = 1 << width
        offset = modulus // 2 if ty.startswith('s') else 0
        rhs = ((b << 8) | (b >> 24)) % (1 << 32) if mutant and i == 0 else b
        if mutant and i == 5:
            op = 'add'
        output = 0
        for bit in range(0, 32, width):
            x = ((a >> bit) + offset) % modulus - offset
            y = ((rhs >> bit) + offset) % modulus - offset
            exact = x + y if op == 'add' else x - y
            clipped = min(modulus - offset - 1, max(-offset, exact))
            output |= (clipped % modulus) << bit
        results.append(output)
    return tuple(results)
