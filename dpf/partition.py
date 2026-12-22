"""Division of a radial feeder into areas (connected subtrees).

A boundary may be placed on ANY branch: it is identified by its downstream
bus.  In practice the boundaries follow from where the processors and the
communication links are; here they are drawn at random or chosen to balance
the area sizes."""
import numpy as np


class Area:
    __slots__ = ("id", "head", "root", "owned", "parent", "children", "n_nodes")


class Partition:
    def __init__(self, f, cuts):
        self.f, cutset = f, set(cuts)
        rank = {b: k for k, b in enumerate(f.order)}
        cuts = sorted(cutset, key=rank.get)
        self.cuts = cuts
        ids = {b: k + 1 for k, b in enumerate(cuts)}        # area 0 holds the substation
        owner = {f.source: 0}
        A = []
        for k in range(len(cuts) + 1):
            a = Area(); a.id = k; a.owned = []; a.children = []; a.n_nodes = 0
            a.head = None if k == 0 else cuts[k - 1]
            a.root = f.source if k == 0 else f.parent[cuts[k - 1]]
            a.parent = None
            A.append(a)
        for b in f.order[1:]:
            o = ids.get(b, None)
            owner[b] = owner[f.parent[b]] if o is None else o
            A[owner[b]].owned.append(b)
            A[owner[b]].n_nodes += len(f.nodes[b])
        for a in A[1:]:
            if a.root == f.source:
                raise ValueError("boundary directly at the source")
            a.parent = owner[a.root]
            A[a.parent].children.append(a.id)
        self.areas = A
        self.depth_of = [1] * len(A)
        for a in A[1:]:                       # parents precede children
            self.depth_of[a.id] = self.depth_of[a.parent] + 1
        self.down = sorted(range(len(A)), key=lambda k: self.depth_of[k])
        self.up = self.down[::-1]

    K = property(lambda s: len(s.areas))
    depth = property(lambda s: max(s.depth_of))
    max_area = property(lambda s: max(a.n_nodes for a in s.areas))


def _candidates(f):
    return [b for b in f.order[1:] if f.parent[b] != f.source]


def random_partition(f, K, rng, rel=0.15):
    """K areas with boundaries on randomly drawn branches; every area keeps at
    least rel*N/K nodes so that no processor is left with an almost empty area."""
    N = sum(len(f.nodes[b]) for b in f.order[1:])
    smin = max(1, int(rel * N / K))
    c = _candidates(f)
    sub = {b: len(f.nodes[b]) for b in f.order}
    sub[f.source] = 0
    for b in reversed(f.order[1:]):
        sub[f.parent[b]] += sub[b]
    top, cuts, size = {b: 0 for b in f.order}, [], {}
    cutset = set()
    def owner(b):
        while b not in cutset and b != f.source:
            b = f.parent[b]
        return b
    size[f.source] = N
    for j in rng.permutation(len(c)):
        b = c[j]
        if len(cuts) == K - 1:
            break
        if sub[b] < smin:
            continue
        o = owner(b)
        below = sub[b] - sum(size_tot[x] for x in cuts if _under(f, x, b, cutset | {b})) if cuts else sub[b]
        if below >= smin and size[o] - below >= smin:
            cuts.append(b); cutset.add(b)
            size[o] -= below; size[b] = below
            size_tot[b] = sub[b]
    return Partition(f, cuts)


size_tot = {}


def _under(f, x, b, stop):
    """True if the first cut met going up from x is b."""
    x = f.parent[x]
    while x != f.source and x not in stop:
        x = f.parent[x]
    return x == b


def _cuts_for(f, s):
    w, cuts = {b: len(f.nodes[b]) for b in f.order}, []
    for b in reversed(f.order[1:]):
        u = f.parent[b]
        if w[b] >= s and u != f.source:
            cuts.append(b)
        else:
            w[u] += w[b]
    return cuts


def balanced_partition(f, K):
    """Bottom-up: cut a branch as soon as the uncut subtree below it reaches
    the target size; the target is searched so that K areas result."""
    if K == 1:
        return Partition(f, [])
    N = sum(len(f.nodes[b]) for b in f.order)
    best = None
    for s in np.unique(np.round(np.geomspace(1, N, 600)).astype(int)):
        c = _cuts_for(f, s)
        p = abs(len(c) + 1 - K)
        if best is None or p < best[0] or (p == best[0] and s > best[1]):
            best = (p, s, c)
    return Partition(f, best[2])
