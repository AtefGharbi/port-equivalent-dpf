"""Compares the boundary Jacobian G (Kron reduction, eq. (6)) of one leaf area
with central finite differences of the boundary current."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from common import *
from dpf.area import NodalArea

for name, K in (("ieee13", 4), ("ieee34", 6), ("ieee123", 10), ("ieee8500", 16)):
    f, V0, Vr = feeder(name)
    P = random_partition(f, K, np.random.default_rng([11]))
    a = max((x for x in P.areas[1:] if not x.children), key=lambda x: x.n_nodes)
    m = NodalArea(f, P, a.id, Vr); m.set_load()
    v = m.v.copy(); m.solve(1e-7)
    G = m.equivalent("jeq")[2]
    k = len(v); h = 1e-3 * abs(v[0]); J = np.zeros((2 * k, 2 * k))
    for j in range(2 * k):
        d = np.zeros(2 * k); d[j] = h; r = []
        for s in (1, -1):
            m.v = v + s * (d[:k] + 1j * d[k:]); m.solve(1e-7)
            i = m.i_out(); r.append(np.r_[i.real, i.imag])
        J[:, j] = (r[0] - r[1]) / (2 * h)
    e = np.linalg.norm(G - J) / np.linalg.norm(J)
    print(f"{name}: area of {a.n_nodes} nodes, relative difference {e:.1e}")
    assert e < 1e-4
print("OK")
