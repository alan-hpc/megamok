"""Check bounded producer/MMA/epilogue and pass-reuse dependencies of real scheduler traces."""
import collections
import json
from pathlib import Path


def check(case, stages, pull_x):
    tasks = case['tasks']
    bm, h, i, sms, cap, np = (case[k] for k in ('bm', 'h', 'i', 'sms', 'cap', 'np'))
    clusters, le = sms // 2, len(case['rows'])
    names, parents, ids = [], [], {}

    def node(name):
        if name not in ids:
            ids[name] = len(names)
            names.append(name)
            parents.append(set())
        return ids[name]

    def edge(parent, child):
        parents[node(child)].add(node(parent))

    by_cluster = [[] for _ in range(clusters)]
    producers = collections.defaultdict(list)
    pass_blocks = collections.defaultdict(set)
    for t in tasks:
        g, q, c, phase, expert, row, rows, nb, mp = t
        by_cluster[c].append(t)
        block = (row + nb * bm) // bm
        if phase in (1, 5):
            producers[(phase, q, block)].append(g)
        if expert < le:
            pass_blocks[q].update(range(row // bm, (row + rows) // bm))

    def ready(phase, q, block):
        key = ('counter', phase, q, block)
        ps = producers[(phase, q, block)]
        assert ps, (key, case)
        for g in ps:
            edge(('epi', g), key)
        return key

    for q in range(np):
        for b in pass_blocks[q]:
            edge(('pass_ready', q), ('dy', q, b))
            if q > 0 or pull_x:
                edge(('pass_ready', q), ('x', q, b))
        if q:
            for c in range(clusters):
                edge(('pass_end', c, q - 1), ('pass_ready', q))

    for c, local in enumerate(by_cluster):
        mseq, nseq, mmaseq = [], [], []
        for index, t in enumerate(local):
            g, q, _, phase, expert, row, rows, nb, mp = t
            shared = expert == le
            block = (row + nb * bm) // bm
            kblocks = h // 64 if phase in (1, 5) else 2 * i // 64 if phase == 2 else rows // 64
            assert kblocks > 0
            mdeps, ndeps = [], []
            if phase == 5:
                ndeps.append(('x', q, block))
            elif phase == 1 and not shared:
                ndeps.append(('dy', q, block))
                if q > 0:
                    ndeps.append(ready(5, q, block))
                    edge(ready(5, q, block), ('epi', g))
            elif phase == 2:
                ndeps.append(ready(1, q, block))
                if not shared:
                    edge(ready(1, q, block), ('epi', g))
            elif phase in (3, 4):
                for b in range(row // bm, (row + rows) // bm):
                    mdeps.append(ready(1, q, b))
                    ndeps.append(ready(1, q, b))
                    if phase == 4 and not shared and (q > 0 or pull_x):
                        ndeps.append(('x', q, b))

            for k in range(kblocks):
                m, n, mma = ('M', g, k), ('N', g, k), ('MMA', g, k)
                for p in mdeps:
                    edge(p, m)
                for p in ndeps:
                    edge(p, n)
                for prev, now in ((mseq, m), (nseq, n), (mmaseq, mma)):
                    if prev:
                        edge(prev[-1], now)
                # Each shared-memory stage needs its earlier MMA's empty credit.
                if len(mmaseq) >= stages:
                    edge(mmaseq[-stages], m)
                    edge(mmaseq[-stages], n)
                edge(m, mma)
                edge(n, mma)
                # At most two outstanding accumulators per cluster.
                if k == 0 and index >= 2:
                    edge(('epi', local[index - 2][0]), mma)
                mseq.append(m)
                nseq.append(n)
                mmaseq.append(mma)
            edge(mmaseq[-1], ('epi', g))
            if index:
                edge(('epi', local[index - 1][0]), ('epi', g))
            edge(('epi', g), ('pass_end', c, q))
        # Even an empty CTA executes the pass callback. It does not wait for a nonexistent tile.
        for q in range(np):
            node(('pass_end', c, q))
            if q:
                edge(('pass_end', c, q - 1), ('pass_end', c, q))

    children = [[] for _ in names]
    degrees = []
    for n, ps in enumerate(parents):
        degrees.append(len(ps))
        for p in ps:
            children[p].append(n)
    queue = collections.deque(n for n, d in enumerate(degrees) if d == 0)
    done = 0
    while queue:
        n = queue.popleft()
        done += 1
        for ch in children[n]:
            degrees[ch] -= 1
            if degrees[ch] == 0:
                queue.append(ch)
    assert done == len(names), {'blocked': [names[n] for n,d in enumerate(degrees) if d][:20],
                                'case': {k:v for k,v in case.items() if k != 'tasks'},
                                'stages': stages, 'pull_x': pull_x}
    return len(names), sum(map(len, parents))
