# SPDX-License-Identifier: Apache-2.0
"""A complete word and one feasible per-address order, without choosing a scheduler."""
import hashlib
from pathlib import Path
import struct
import sys
import collections


def need(ok, what):
    if not ok:
        raise ValueError(what)


def stamp(group, lane):
    value = (0x9de1869d << 32) ^ (group << 16) ^ lane
    return value, value ^ 0xffffffffffffffff


def decode(token, group, allow_empty):
    first, second = token
    lane = first & 65535
    need(lane < 64 + int(allow_empty) and stamp(group, lane) == (first, second),
         ('torn or foreign word', group, token))
    return lane


def verify(group, rows, mode):
    b = rows[0]
    events = rows[1:]
    start = 0xffffffe0 + group % 31
    order = [(group * 37 + 29 * j) % 64 for j in range(64)] if mode == 2 else list(range(64))
    points = {}
    cas = []
    observed = {}
    steps = []
    need(b[6] == (start + 64) % (1 << 32) and not b[7] and b[8] == stamp(group, 64)[0],
         ('incorrect final sum, reduction or guard', group))
    last, winner, final = (decode(b[i:i+2], group, False) for i in (0, 2, 4))
    for lane, r in enumerate(events):
        need(r[7] == lane and r[8] == stamp(group, lane)[0] ^ 0xa57dc272b7461003,
             ('overwritten lane or guard', group, lane))
        old = decode(r[:2], group, True)
        need(old not in points, ('duplicate exchange', group, lane))
        points[old] = lane
        cas.append(decode(r[2:4], group, True))
        observed[lane] = decode(r[4:6], group, False)
        steps.append((r[6] - start) % (1 << 32))
    need(sorted(steps) == list(range(64)), ('lost or repeated add', group))
    need(cas == [64 if lane == winner else winner for lane in range(64)], ('impossible CAS', group))
    chain = []
    predecessor = 64
    while predecessor in points:
        chain.append(points.pop(predecessor))
        predecessor = chain[-1]
    need(len(chain) == 64 and predecessor == last and not points, ('broken exchange chain', group))
    # Each load follows its own store. Seeing another lane's token orders
    # the latter store after this lane's store. A cycle among distinct
    # writers or any outgoing edge from the final writer is impossible.
    need(observed[final] == final, ('stale final writer', group))
    indegree = [0] * 64
    for lane, writer in observed.items():
        if writer != lane:
            indegree[writer] += 1
    ready = [i for i in range(64) if not indegree[i]]
    reached = 0
    while ready:
        i = ready.pop()
        reached += 1
        j = observed[i]
        if i != j:
            indegree[j] -= 1
            if not indegree[j]:
                ready.append(j)
    need(reached == 64, ('store order cycle', group))
    if mode:
        need(chain == order and winner == order[0] and final == order[-1] and
             all(steps[i] == j and observed[i] == i for j, i in enumerate(order)), ('wrong turn order', group))
    # Each bit of this record was verified above, modulo legal ordering.
    stable = struct.pack('<9Q', group, b[6], b[7], b[8], reached, len(chain), len(set(steps)), cas.count(64), len(events))
    return stable, (winner, last, final, sum(i != v for i, v in observed.items()))


def check(path, mode):
    data = path.read_bytes()
    need(len(data) == 2048 * 4160, 'size')
    table = struct.iter_unpack('<6QIIQ', data)
    digest = hashlib.sha256()
    outcomes = collections.Counter()
    for i in range(2048):
        rows = [next(table) for _ in range(65)]
        record, result = verify(i, rows, mode)
        digest.update(record)
        outcomes[result] += 1
    print(path.name, 'histories', sum(outcomes.values()), 'outcome classes', len(outcomes),
          'other store visible', sum(k[3] * n for k, n in outcomes.items()))
    return hashlib.sha256(data).hexdigest(), digest.hexdigest()


def controls(path):
    raw = path.read_bytes()[:4160]
    correct = list(struct.iter_unpack('<6QIIQ', raw))
    verify(0, correct, 1)
    for row, col, why in [
        (1, 0, 'torn or foreign word'), (2, 2, 'torn or foreign word'), (36, 5, 'torn or foreign word'),
        (0, 7, 'incorrect final sum'), (3, 6, 'lost or repeated add'), (64, 8, 'overwritten lane'),
    ]:
        bad = [list(r) for r in correct]
        bad[row][col] ^= 1
        try:
            verify(0, bad, 1)
        except ValueError as exc:
            need(why in str(exc), (exc, row, col))
        else:
            raise ValueError('missed a damaged word')
    for why, changes in [
        ('store order cycle', [(1, 4, 1), (2, 4, 0)]), ('stale final writer', [(64, 4, 1)]),
        ('duplicate exchange', [(6, 0, 64)]), ('broken exchange chain', [(2, 0, 1), (3, 0, 0)]),
        ('impossible CAS', [(16, 2, 64)]),
    ]:
        bad = [list(r) for r in correct]
        for row, col, lane in changes:
            bad[row][col:col+2] = stamp(0, lane)
        try:
            verify(0, bad, 0)
        except ValueError as exc:
            need(why in str(exc), (exc, changes))
        else:
            raise ValueError('missed an impossible history')
    print('11 incorrect words or histories detected')


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        for i, file in enumerate(('concurrent.out', 'turns.out', 'permuted.out')):
            print(check(Path(folder) / file, i))
        controls(Path(folder) / 'turns.out')
